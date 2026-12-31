"""Regression tests for E-05 suggestion project metadata and ad-hoc checklist generation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ai_interviewer.claims.matcher import ExtractedProjectRecord, MatchedProjectRecord
from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.evaluator.asked_handler import (
    _find_repo_identifiers_in_question,
    handle_asked_question,
)
from ai_interviewer.llm_gateway.runtime import (
    BuiltPrompt,
    GenerationConfig,
    MockLLMRuntime,
    RawGeneration,
)
from ai_interviewer.models import CodeSymbol, Project
from ai_interviewer.repo_intel.build_inspector import unknown_build_facts
from ai_interviewer.repo_intel.git_inspector import GitFacts
from ai_interviewer.repo_intel.profiler import ProjectProfile, RankedFileScore, Repository
from ai_interviewer.state_evidence.validators import ValidationContext


def _init_git_repo(repo_dir: Path, files: dict[str, str]) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def _setup_two_project_session(tmp_path: Path) -> tuple[AuthentIQCopilot, Path, Path]:
    selfchat_dir = tmp_path / "selfchat"
    _init_git_repo(
        selfchat_dir,
        {
            "selfchat/message.py": (
                "import json\n"
                "from pathlib import Path\n\n"
                "def find_tags(text: str) -> list[str]:\n"
                "    return [w for w in text.split() if w.startswith('#')]\n\n"
                "def append_jsonl(log_path: Path, record: dict) -> None:\n"
                "    line = json.dumps(record) + '\\n'\n"
                "    with log_path.open('a', encoding='utf-8') as handle:\n"
                "        handle.write(line)\n"
                "        handle.flush()\n"
            ),
        },
    )
    tlawng_dir = tmp_path / "tlawng-raft"
    _init_git_repo(
        tlawng_dir,
        {
            "src/game.js": (
                "function createRng(seed) {\n"
                "  let state = seed >>> 0;\n"
                "  return () => (state = (state * 1664525 + 1013904223) >>> 0) / 4294967296;\n"
                "}\n"
                "function stepSimulation(state, fixedDt) {\n"
                "  state.difficulty += fixedDt * 0.1;\n"
                "  return state;\n"
                "}\n"
            ),
            "test/game.test.js": (
                "const assert = require('assert');\n"
                "// deterministic seeded rng test\n"
                "assert.strictEqual(1 + 1, 2);\n"
            ),
        },
    )

    resume_pdf = tmp_path / "resume.pdf"
    resume_pdf.write_bytes(b"%PDF-1.4\n")
    resume_file = tmp_path / "resume.txt"
    resume_file.write_text(
        "PROJECTS\n"
        "Selfchat - Terminal Chat Log\n"
        "- Built append-only JSONL storage in Python standard library\n\n"
        "Tlawng Raft - Browser Survival Game\n"
        "- Built dependency-free JavaScript game with seeded RNG and fixed timestep\n",
        encoding="utf-8",
    )
    jd_file = tmp_path / "jd.md"
    jd_file.write_text(
        "# Requirements\n"
        "- JavaScript game simulation, seeded RNG, fixed timestep, and difficulty tuning\n"
        "- Testing without external frameworks\n",
        encoding="utf-8",
    )

    def _responder(prompt: BuiltPrompt, _cfg: GenerationConfig) -> RawGeneration:
        tid = prompt.task_id
        if tid == "MT-01":
            return RawGeneration(
                text=json.dumps({
                    "projects": [
                        {"name": "Selfchat", "technologies": ["python", "jsonl"], "bullets": []},
                        {"name": "Tlawng Raft", "technologies": ["javascript"], "bullets": []},
                    ]
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-02":
            return RawGeneration(
                text=json.dumps({"claims": [{"claim_type": "feature", "quote": "Built feature"}]}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-03":
            return RawGeneration(
                text=json.dumps({"label": "not_found", "excerpt_id": None}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-04":
            return RawGeneration(
                text=json.dumps({
                    "requirements": [
                        {"quote": "JavaScript game simulation", "skills": ["javascript"], "assessable": True}
                    ]
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-05":
            return RawGeneration(
                text=json.dumps({"decisions": []}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-06":
            return RawGeneration(
                text=json.dumps({"area": "understanding", "level": 2, "identifiers": []}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-07":
            # Ground fact against first supplied excerpt
            eid = "ex_1"
            for line in prompt.user_content.splitlines():
                if line.startswith('[UNTRUSTED_DATA label="excerpt[0]:'):
                    eid = line.split("excerpt[0]:", 1)[1].split('"', 1)[0]
                    break
            return RawGeneration(
                text=json.dumps({
                    "facts": [
                        {"text": "Uses deterministic implementation in matched repository.", "excerpt_ids": [eid], "required": True}
                    ]
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "EV-01":
            eid = "ex_1"
            for line in prompt.user_content.splitlines():
                if line.startswith('[UNTRUSTED_DATA label="excerpt[0]:'):
                    eid = line.split("excerpt[0]:", 1)[1].split('"', 1)[0]
                    break
            return RawGeneration(
                text=json.dumps({
                    "status": "supported",
                    "supporting_excerpt_ids": [eid],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": "L1-L5",
                    "explanation": "Supported by code excerpt.",
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-08":
            import re as _re

            m = _re.search(r"required_exact_fact_ids=(\[[^\]]*\])", prompt.user_content)
            fids = json.loads(m.group(1)) if m else []
            return RawGeneration(
                text=json.dumps({
                    "fact_results": [{"fact_id": fid, "status": "covered"} for fid in fids],
                    "specificity": "specific_correct",
                    "manipulation_flags": [],
                }),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        if tid == "MT-09":
            return RawGeneration(
                text=json.dumps({"assertions": []}),
                finish_reason="stop",
                evaluation_provenance="runtime_declared",
            )
        return RawGeneration(
            text=json.dumps({"followup_question": "Can you elaborate?", "target_expected_fact_ids": ["f1"], "rationale": "Clarify"}),
            finish_reason="stop",
            evaluation_provenance="runtime_declared",
        )

    class _CustomRuntime(MockLLMRuntime):
        def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
            return self._responder(prompt, config)  # type: ignore[misc]

    copilot = AuthentIQCopilot(runtime=_CustomRuntime(responder=_responder))
    copilot.start(
        resume={"text_path": str(resume_file), "pdf_path": str(resume_pdf)},
        repos=[
            {"name": "selfchat", "path": str(selfchat_dir), "url": "https://example.com/selfchat"},
            {"name": "tlawng-raft", "path": str(tlawng_dir), "url": "https://example.com/tlawng-raft"},
        ],
        job_description={"path": str(jd_file)},
        build_results=[],
        mode="copilot",
    )
    return copilot, selfchat_dir, tlawng_dir


def test_suggestion_project_label_matches_question_evidence_not_ranking_index(tmp_path: Path) -> None:
    """A suggestion about selfchat/message.py must never be labelled 'Tlawng Raft'."""
    copilot, _, _ = _setup_two_project_session(tmp_path)
    assert copilot._selector_state is not None  # noqa: SLF001
    names_by_id = copilot._selector_state.project_names_by_id  # noqa: SLF001
    prep = copilot._preparation  # noqa: SLF001
    assert prep is not None and prep.matched is not None

    for rec in prep.matched.projects:
        if rec.project.repo_name == "selfchat":
            assert "Selfchat" in names_by_id[rec.project.project_id]
            assert "Tlawng Raft" not in names_by_id[rec.project.project_id]
        elif rec.project.repo_name == "tlawng-raft":
            assert "Tlawng Raft" in names_by_id[rec.project.project_id]
            assert "Selfchat" not in names_by_id[rec.project.project_id]

    for _ in range(4):
        sugg = copilot.suggest()
        q = (sugg.get("question") or "").lower()
        proj_label = sugg.get("project") or ""
        if "selfchat" in q or "find_tags" in q or "append_jsonl" in q:
            assert "Selfchat" in proj_label
            assert "Tlawng Raft" not in proj_label
        elif "tlawng" in q or "createrng" in q or "stepsimulation" in q:
            assert "Tlawng Raft" in proj_label
            assert "Selfchat" not in proj_label
        copilot.asked(sugg["question"])
        copilot.record("Implemented directly in the repository.")


def test_e05_three_actual_questions_asked_to_record_flow(tmp_path: Path) -> None:
    """Trace all three E-05 questions through asked() -> record() with strict grounding."""
    copilot, _, _ = _setup_two_project_session(tmp_path)

    # 1. Tlawng Raft question -> maps to tlawng-raft, builds checklist, assesses answer
    copilot.suggest()
    copilot.asked("In Tlawng Raft, how did you implement the seeded RNG, fixed timestep, testing and difficulty tuning?")
    rec1 = copilot.current_asked_record
    assert rec1 is not None
    assert rec1.insufficient_evidence is False
    assert rec1.checklist_mode == "adhoc_pending"
    assert rec1.pending_checklist is not None
    assert rec1.pending_checklist.repo_name == "tlawng-raft"
    assert len(rec1.pending_checklist.excerpts) >= 1
    fb1 = copilot.record("createRng uses a seeded LCG and stepSimulation advances difficulty with fixedDt.")
    assert "insufficient validated checklist evidence" not in fb1["assessment"]
    assert copilot.asked_history[-1].expected_facts

    # 2. Selfchat question -> maps to selfchat, builds checklist, assesses answer
    copilot.suggest()
    copilot.asked("In Selfchat, how do you handle append-only JSONL storage and interrupted writes?")
    rec2 = copilot.current_asked_record
    assert rec2 is not None
    assert rec2.insufficient_evidence is False
    assert rec2.checklist_mode == "adhoc_pending"
    assert rec2.pending_checklist is not None
    assert rec2.pending_checklist.repo_name == "selfchat"
    assert len(rec2.pending_checklist.excerpts) >= 1
    fb2 = copilot.record("append_jsonl serializes each JSON line and flushes the file handle.")
    assert "insufficient validated checklist evidence" not in fb2["assessment"]
    assert copilot.asked_history[-1].expected_facts

    # 3. Cross-project question without unambiguous single repo -> remains unassessable
    copilot.suggest()
    copilot.asked("Across both projects, why did you choose dependency-free JavaScript and the Python standard library?")
    rec3 = copilot.current_asked_record
    assert rec3 is not None
    assert rec3.insufficient_evidence is True
    assert rec3.expected_facts == []
    fb3 = copilot.record("To avoid external dependencies.")
    assert "insufficient validated checklist evidence" in fb3["assessment"]


def test_ambiguous_multi_repo_question_and_missing_evidence_stay_unassessable(tmp_path: Path) -> None:
    """Ambiguous multi-repo questions and unmatched technical claims never fabricate checklists."""
    selfchat_dir = tmp_path / "selfchat"
    _init_git_repo(selfchat_dir, {"selfchat/store.py": "def append_jsonl():\n    pass\n"})
    tlawng_dir = tmp_path / "tlawng-raft"
    _init_git_repo(tlawng_dir, {"src/game.js": "function step() {}\n"})

    ctx = ValidationContext(
        repo_paths={"selfchat": str(selfchat_dir), "tlawng-raft": str(tlawng_dir)},
        resume_text="",
        jd_text="",
        build_texts={},
    )
    matched_records = [
        MatchedProjectRecord(
            project=Project(
                project_id="p_selfchat",
                name="Selfchat",
                source_span=(0, 8),
                match_status="matched",
                repo_name="selfchat",
                build_status="unknown",
            ),
            extracted=ExtractedProjectRecord(
                project_id="p_selfchat",
                raw_title="Selfchat",
                unique_name="Selfchat",
                source_span=(0, 8),
                start_line=1,
                end_line=1,
                section_type="projects",
                extraction_source="deterministic_fallback",
            ),
        ),
        MatchedProjectRecord(
            project=Project(
                project_id="p_tlawng",
                name="Tlawng Raft",
                source_span=(10, 21),
                match_status="matched",
                repo_name="tlawng-raft",
                build_status="unknown",
            ),
            extracted=ExtractedProjectRecord(
                project_id="p_tlawng",
                raw_title="Tlawng Raft",
                unique_name="Tlawng Raft",
                source_span=(10, 21),
                start_line=2,
                end_line=2,
                section_type="projects",
                extraction_source="deterministic_fallback",
            ),
        ),
    ]
    profiles = {
        "selfchat": ProjectProfile(
            repo_name="selfchat",
            repository=Repository(repo_name="selfchat", file_count=1, parsed_file_count=1, languages={"python": 1}, git=GitFacts(available=True), build=unknown_build_facts()),
            symbols=(CodeSymbol(symbol_id="sym_1", repo_name="selfchat", path="selfchat/store.py", name="append_jsonl", kind="function", start_line=1, end_line=2, content_hash="a" * 64, rank_score=1.0),),
            ranked_files=(RankedFileScore(path="selfchat/store.py", language="python", rank=1, score=1.0),),
        ),
        "tlawng-raft": ProjectProfile(
            repo_name="tlawng-raft",
            repository=Repository(repo_name="tlawng-raft", file_count=1, parsed_file_count=1, languages={"javascript": 1}, git=GitFacts(available=True), build=unknown_build_facts()),
            symbols=(CodeSymbol(symbol_id="sym_2", repo_name="tlawng-raft", path="src/game.js", name="step", kind="function", start_line=1, end_line=1, content_hash="b" * 64, rank_score=1.0),),
            ranked_files=(RankedFileScore(path="src/game.js", language="javascript", rank=1, score=1.0),),
        ),
    }

    # Ambiguous mention of both repositories
    ambig_proj, _ = _find_repo_identifiers_in_question(
        "Compare Selfchat and Tlawng Raft architecture.",
        matched_records=matched_records,
        profiles=profiles,
    )
    assert ambig_proj is None

    ambig_out = handle_asked_question(
        asked_question="Compare Selfchat and Tlawng Raft architecture.",
        turn_index=1,
        outstanding=None,
        pool=None,
        selector_state=None,
        matched_records=matched_records,
        profiles=profiles,
        validation_context=ctx,
        gateway=None,
    )
    assert ambig_out.record.insufficient_evidence is True
    assert ambig_out.record.expected_facts == []

    # Missing evidence on a matched repository
    missing_out = handle_asked_question(
        asked_question="In Selfchat, how does the GraphQL federation gateway work?",
        turn_index=2,
        outstanding=None,
        pool=None,
        selector_state=None,
        matched_records=matched_records,
        profiles=profiles,
        validation_context=ctx,
        gateway=None,
    )
    assert missing_out.record.insufficient_evidence is True
    assert missing_out.record.checklist_reason == "no_matching_repository_code_excerpts"
    assert missing_out.record.expected_facts == []
