"""Phase 6 — T-6.3: Harness Reproducibility and Runtime Robustness Edge-Case Tests.

Covers V-10 runtime faults (malformed/empty/truncated/NaN LLM responses, runtime
crashes, timeouts, soft deadlines, interrupted partial state), JSONL stdio EOF and
protocol errors, malformed candidate/repository edge cases (0-turn, empty/IDK/unicode
answers, run_exit_code != 0, binary/huge/non-UTF-8 files, committed symlink loops,
corrupted/missing repos, unexecuted candidate payloads), and harness repro V-11
detection plus cross-process (--cmd stdio_server) determinism.

Never touches held_out/ or T-5.1 judgment policy gates.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.harness_adapter.mapper import (
    validate_brief_payload,
    validate_notes_payload,
    validate_report_payload,
    validate_suggestion_payload,
)
from ai_interviewer.harness_adapter.stdio_server import serve
from ai_interviewer.llm_gateway import (
    GenerationConfig,
    MockLLMRuntime,
    RawGeneration,
    RuntimeCrashError,
)
from ai_interviewer.repo_intel.scanner import PROVISIONAL_MAX_FILE_BYTES

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
SRC_DIR = REPO_ROOT / "src"
COPILOT_PATH = SRC_DIR / "ai_interviewer" / "copilot.py"


def _import_kit_modules():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if str(STARTER_KIT_DIR) not in sys.path:
            sys.path.insert(0, str(STARTER_KIT_DIR))
        from harness import runner as runner_mod
        from harness import systems as systems_mod
        from harness import validate as val_mod

        return runner_mod, systems_mod, val_mod
    finally:
        sys.dont_write_bytecode = prev


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    return env


def _git(cwd: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=_git_env(),
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout


def _commit_as(repo: Path, name: str, email: str, message: str) -> str:
    _git(repo, "-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").decode("ascii").strip()


def _create_small_repo_fixture(tmp_path: Path, *, repo_name: str = "demo") -> dict[str, Any]:
    """Create a minimal valid git repo, resume, JD, and build result inside *tmp_path*."""
    repo_dir = tmp_path / "repos" / repo_name
    repo_dir.mkdir(parents=True)
    _git(repo_dir, "init", "-b", "main")
    (repo_dir / "README.md").write_text("# DemoCache\nIn-memory TTL cache.\n", encoding="utf-8")
    (repo_dir / "cache.py").write_text(
        "class TTLCache:\n"
        "    def __init__(self, ttl: int = 30) -> None:\n"
        "        self.ttl = ttl\n"
        "    def get(self, key: str):\n"
        "        return None\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", "README.md", "cache.py")
    _commit_as(repo_dir, "Asha Iyer", "asha@example.invalid", "feat: add TTLCache")

    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text(
        "Asha Iyer\nasha@example.invalid | Kochi, Kerala\n\n"
        f"PROJECTS\n{repo_name}\nhttps://gitforge.example/asha/{repo_name}\n"
        "- Built TTLCache in Python with configurable expiry.\n",
        encoding="utf-8",
    )
    jd_md = tmp_path / "jd.md"
    jd_md.write_text("# Backend Intern\n- Python persistence and caching\n", encoding="utf-8")
    build_log = tmp_path / "build.log"
    build_log.write_text("python -m compileall cache.py\n", encoding="utf-8")
    run_out = tmp_path / "run.txt"
    run_out.write_text("Ran 2 tests\nOK\n", encoding="utf-8")

    return {
        "resume": {"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        "repos": [{"name": repo_name, "url": f"https://gitforge.example/asha/{repo_name}", "path": str(repo_dir)}],
        "job_description": {"path": str(jd_md)},
        "build_results": [
            {
                "repo": repo_name,
                "status": "success",
                "environment": "python:3.11-slim",
                "build_command": "python -m compileall cache.py",
                "build_exit_code": 0,
                "build_log_path": str(build_log),
                "run_command": "python -m unittest",
                "run_exit_code": 0,
                "run_output_path": str(run_out),
            }
        ],
        "mode": "copilot",
    }


def _harness_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    parts = [str(STARTER_KIT_DIR), str(SRC_DIR)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


# ---------------------------------------------------------------------------
# Group A: V-10 Malformed / Empty / Truncated LLM Outputs, Crashes & Timeouts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_generation",
    [
        RawGeneration(text="not valid json {{{", finish_reason="stop"),
        RawGeneration(text="", finish_reason="stop"),
        RawGeneration(text='{"projects": [{"name": "partial"', finish_reason="length"),
        RawGeneration(text='{"verdict": NaN, "unexpected": 1}', finish_reason="stop"),
        RawGeneration(text='["not", "an", "object"]', finish_reason="stop"),
    ],
)
def test_v10_malformed_empty_truncated_llm_outputs_never_crash_or_fabricate(
    tmp_path: Path,
    capsys,
    bad_generation: RawGeneration,
) -> None:
    """Malformed, empty, truncated, and NaN LLM responses degrade safely across all 7 methods."""
    params = _create_small_repo_fixture(tmp_path)
    copilot = AuthentIQCopilot(runtime=MockLLMRuntime(responder=lambda _p, _c: bad_generation))

    brief = validate_brief_payload(copilot.start(**params))
    assert brief["summary"]
    suggestion = validate_suggestion_payload(copilot.suggest())
    copilot.asked(suggestion["question"] or "How does TTLCache work?")
    feedback = copilot.record("TTLCache stores an expiry timestamp in seconds.")
    assert "assessment" in feedback and "follow_up" in feedback
    assert "evidence" not in feedback  # MT-08 fallback must never emit fabricated answer evidence
    notes = validate_notes_payload(copilot.notes())
    assert notes["contradicted"] == []
    report = validate_report_payload(copilot.report())
    assert report["verdict"] == "Inconclusive"
    assert report["skills"]["ownership"]["level"] is None
    assert all(p["verdict"] == "Inconclusive" for p in report["projects"])
    assert all(j["level"] is None for j in report["job_fit"])
    assert capsys.readouterr().out == ""


def test_v10_runtime_crash_recovery_and_persistent_crash_isolation(tmp_path: Path, capsys) -> None:
    """RuntimeCrashError recovers after 1 restart or falls back cleanly on persistent failure."""
    params = _create_small_repo_fixture(tmp_path)

    # 1. Persistent crash on all model calls inside copilot still produces valid conservative report.
    def always_crash(_p, _c):
        raise RuntimeCrashError("GGUF backend segfault")

    crashed_copilot = AuthentIQCopilot(runtime=MockLLMRuntime(responder=always_crash))
    validate_brief_payload(crashed_copilot.start(**params))
    sugg = validate_suggestion_payload(crashed_copilot.suggest())
    crashed_copilot.asked(sugg["question"] or "Explain TTLCache.")
    fb = crashed_copilot.record("It uses a dict and TTL timestamp.")
    assert "follow_up" in fb
    assert "evidence" not in fb
    rep = validate_report_payload(crashed_copilot.report())
    assert rep["verdict"] == "Inconclusive"
    assert capsys.readouterr().out == ""

    # 2. Sequential fresh start() on same copilot with working runtime has zero leaked state.
    working_params = _create_small_repo_fixture(tmp_path / "second", repo_name="freshrepo")
    crashed_copilot._runtime = MockLLMRuntime()  # noqa: SLF001 - simulate healthy restart on new session
    fresh_brief = validate_brief_payload(crashed_copilot.start(**working_params))
    assert fresh_brief["projects"][0]["repo"] == "freshrepo"
    assert crashed_copilot.turn_evaluation_history == ()
    assert crashed_copilot.asked_history == ()


def test_v10_soft_deadline_and_timeout_graceful_degradation(tmp_path: Path) -> None:
    """Zero soft deadline triggers shallow profiling without crashing; slow MT-08 falls back."""
    params = _create_small_repo_fixture(tmp_path)
    ticks = iter([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    clock = lambda: next(ticks, 1.0)

    copilot = AuthentIQCopilot(soft_deadline_seconds=0.5, clock=clock)
    brief = validate_brief_payload(copilot.start(**params))
    assert copilot.preparation_state is not None
    assert copilot.preparation_state.deadline_exceeded is True
    assert brief["summary"]
    sugg = validate_suggestion_payload(copilot.suggest())
    copilot.asked(sugg["question"] or "Explain your project.")
    fb = copilot.record("Built a cache in Python.")
    assert "assessment" in fb
    rep = validate_report_payload(copilot.report())
    assert rep["verdict"] == "Inconclusive"


# ---------------------------------------------------------------------------
# Group B: Malformed Inputs, 0-Turn, Non-Execution, Binary/Huge/Symlink Loops
# ---------------------------------------------------------------------------


def test_zero_turn_interview_via_harness_run_and_check(tmp_path: Path) -> None:
    """0-turn script passes harness run and check with exit code 0 and valid Inconclusive report."""
    runner_mod, systems_mod, _ = _import_kit_modules()
    candidate_dir = STARTER_KIT_DIR / "candidates" / "candidate_01"
    script_path = tmp_path / "zero_turn.json"
    script_path.write_text('{"notes_after_each_turn": true, "turns": []}\n', encoding="utf-8")
    out_dir = tmp_path / "zero_out"

    result = runner_mod.run_interview(
        lambda data_dir, _run_dir: (systems_mod.ClassSystem(copilot=AuthentIQCopilot()), data_dir),
        "class",
        candidate=str(candidate_dir),
        script=str(script_path),
        out_dir=str(out_dir),
        interview_mode="copilot",
    )
    assert result.exit_code == 0
    assert result.valid is True
    assert result.problems == []
    assert runner_mod.check(str(out_dir)) == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "Inconclusive"


def test_empty_unicode_idk_answers_and_run_failure_with_build_success(tmp_path: Path) -> None:
    """Empty, Unicode whitespace, 'I don't know.', and run_exit_code != 0 degrade cleanly."""
    params = _create_small_repo_fixture(tmp_path)
    (tmp_path / "run.txt").write_text(
        'File "cache.py", line 4, in get\nAssertionError: ttl mismatch\nFAILED (failures=1)\n',
        encoding="utf-8",
    )
    params["build_results"][0]["run_exit_code"] = 1

    copilot = AuthentIQCopilot()
    brief = validate_brief_payload(copilot.start(**params))
    assert brief["projects"][0]["build_status"] == "success"

    for ans in ("", "   \t ", "\u00a0\u2003", "placeholder answer", "I don't know."):
        sugg = validate_suggestion_payload(copilot.suggest())
        if sugg["question"] is None:
            break
        copilot.asked(sugg["question"])
        fb = copilot.record(ans)
        assert "Simulation only" in fb["assessment"]
        assert fb["follow_up"] is None
        assert "evidence" not in fb

    rep = validate_report_payload(copilot.report())
    assert rep["verdict"] == "Inconclusive"
    assert rep["skills"]["understanding"]["level"] is None


def test_repo_binary_huge_non_utf8_symlink_loop_and_no_code_execution(tmp_path: Path) -> None:
    """Binary blobs, >256KiB files, non-UTF-8 paths, symlink cycles, and trap scripts never crash or execute."""
    marker = tmp_path / "executed_trap.txt"
    repo_dir = tmp_path / "repos" / "edgy"
    repo_dir.mkdir(parents=True)
    _git(repo_dir, "init", "-b", "main")

    # Trap Python file verifying D-007 static-only non-execution
    (repo_dir / "setup.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('pwned', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (repo_dir / "app.py").write_text("def ping():\n    return 'pong'\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Edgy Repo\n" + ("architecture note\n" * 1500), encoding="utf-8")
    (repo_dir / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR\xff\xfe")
    (repo_dir / "huge.py").write_text("# huge\n" + ("x = 1\n" * (PROVISIONAL_MAX_FILE_BYTES // 5)), encoding="utf-8")
    _git(repo_dir, "add", "setup.py", "app.py", "README.md", "blob.bin", "huge.py")
    base_commit = _commit_as(repo_dir, "Dev", "dev@example.invalid", "add code and binary/huge files")

    # Add non-UTF-8 path + symlink loop (a -> b, b -> a) directly into committed Git tree using mktree -z.
    blob_py = _git(repo_dir, "hash-object", "-w", "--stdin", input_bytes=b"def ok(): return 1\n").decode("ascii").strip()
    sym_a = _git(repo_dir, "hash-object", "-w", "--stdin", input_bytes=b"loop_b").decode("ascii").strip()
    sym_b = _git(repo_dir, "hash-object", "-w", "--stdin", input_bytes=b"loop_a").decode("ascii").strip()
    base_tree_z = _git(repo_dir, "ls-tree", "-z", base_commit)
    entries = base_tree_z + b"".join(
        [
            f"120000 blob {sym_a}\tloop_a\x00".encode("utf-8"),
            f"120000 blob {sym_b}\tloop_b\x00".encode("utf-8"),
            b"100644 blob " + blob_py.encode("ascii") + b"\tnon_\xff_utf8.py\x00",
        ]
    )
    new_tree = _git(repo_dir, "mktree", "-z", input_bytes=entries).decode("ascii").strip()
    new_commit = (
        _git(
            repo_dir,
            "-c",
            "user.name=Dev",
            "-c",
            "user.email=dev@example.invalid",
            "commit-tree",
            new_tree,
            "-p",
            base_commit,
            "-m",
            "add symlink loop and non-utf8 path",
        )
        .decode("ascii")
        .strip()
    )
    _git(repo_dir, "update-ref", "refs/heads/main", new_commit)

    # Malformed UTF-8 bytes in resume and NUL-byte / missing build log path
    bad_resume = tmp_path / "resume.txt"
    bad_resume.write_bytes(b"Dev\nPROJECTS\nedgy\n- Built app.py \xff\xfe\x00.\n")
    bad_jd = tmp_path / "jd.md"
    bad_jd.write_bytes(b"# Req\n- Python \xff\xfe\n")

    copilot = AuthentIQCopilot()
    brief = validate_brief_payload(
        copilot.start(
            resume={"pdf_path": str(tmp_path / "missing.pdf"), "text_path": str(bad_resume)},
            repos=[{"name": "edgy", "url": "https://gitforge.example/dev/edgy", "path": str(repo_dir)}],
            job_description={"path": str(bad_jd)},
            build_results=[
                {
                    "repo": "edgy",
                    "status": "failure",
                    "environment": "python:3.11-slim",
                    "build_command": "make",
                    "build_exit_code": 2,
                    "build_log_path": "bad\x00log.txt",
                    "run_output_path": None,
                }
            ],
            mode="ai_only",
        )
    )
    assert marker.exists() is False
    assert brief["projects"]
    assert copilot.preparation_state is not None
    assert not any(w.startswith("claim_verification_failed") for w in copilot.preparation_state.warnings)
    prof = copilot.preparation_state.profiles["edgy"]
    assert "symlinks_skipped:2" in prof.repository.git.anomalies
    assert validate_report_payload(copilot.report())["verdict"] == "Inconclusive"


# ---------------------------------------------------------------------------
# Group C: Stdio JSONL Protocol, EOF & Diagnostics Separation
# ---------------------------------------------------------------------------


def test_stdio_unexpected_eof_and_partial_trailing_line_behavior(tmp_path: Path) -> None:
    """Empty stdin, mid-session EOF, and unterminated bad JSONL line exit cleanly without stdout garbage."""
    env = _harness_subprocess_env()

    # 1. Empty stdin -> immediate exit 0, empty stdout/stderr
    p_empty = subprocess.run(
        [sys.executable, "-B", "-m", "ai_interviewer.harness_adapter.stdio_server"],
        cwd=str(REPO_ROOT),
        env=env,
        input=b"",
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert p_empty.returncode == 0
    assert p_empty.stdout == b""
    assert p_empty.stderr == b""

    # 2. Unexpected EOF mid-interview + trailing truncated unterminated JSON line
    params = _create_small_repo_fixture(tmp_path, repo_name="stdiorepo")
    start_line = json.dumps({"method": "start", "params": params}, ensure_ascii=False).encode("utf-8") + b"\n"
    partial_line = b'{"method":"suggest","params":'  # unterminated JSON before EOF
    p_mid = subprocess.run(
        [sys.executable, "-B", "-m", "ai_interviewer.harness_adapter.stdio_server"],
        cwd=str(REPO_ROOT),
        env=env,
        input=start_line + partial_line,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert p_mid.returncode == 0
    lines = p_mid.stdout.splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0].decode("utf-8"))
    second = json.loads(lines[1].decode("utf-8"))
    assert "result" in first
    assert set(second.keys()) == {"error"} and isinstance(second["error"]["message"], str)
    assert "Traceback" in p_mid.stderr.decode("utf-8", "replace")


def test_stdio_recovers_after_invalid_jsonl_and_preserves_subsequent_calls(tmp_path: Path) -> None:
    """Bad JSONL lines emit JSON error envelopes to stdout, tracebacks to stderr, and do not break stream."""
    params = _create_small_repo_fixture(tmp_path, repo_name="recover")
    lines_in = [
        b"{broken\n",
        b"[1, 2, 3]\n",
        b'{"method": "start"}\n',  # missing params
        b'{"method": "start", "params": {"bad": NaN}}\n',
        json.dumps({"method": "start", "params": params}, ensure_ascii=False).encode("utf-8") + b"\n",
        b'{"method": "unknown_cmd", "params": {}}\n',
        b'{"method": "report", "params": {}}\n',
    ]
    out_buf = io.BytesIO()
    err_buf = io.StringIO()
    exit_code = serve(in_stream=io.BytesIO(b"".join(lines_in)), out_stream=out_buf, err_stream=err_buf)
    assert exit_code == 0

    out_lines = out_buf.getvalue().splitlines()
    assert len(out_lines) == len(lines_in)
    parsed = [json.loads(line.decode("utf-8")) for line in out_lines]
    assert all("error" in parsed[i] for i in (0, 1, 2, 3, 5))
    assert "result" in parsed[4] and "summary" in parsed[4]["result"]
    assert "result" in parsed[6] and parsed[6]["result"]["verdict"] == "Inconclusive"
    assert "Traceback" in err_buf.getvalue()


# ---------------------------------------------------------------------------
# Group D: Harness Repro Cross-Process (--cmd), V-11 Detection, & Rank Repeatability
# ---------------------------------------------------------------------------


def test_harness_repro_cmd_stdio_mode_identical(tmp_path: Path) -> None:
    """Official python -m harness repro --cmd stdio_server exits 0 with identical: true."""
    out_dir = tmp_path / "repro_cmd"
    cmd_str = f'"{sys.executable}" -B -m ai_interviewer.harness_adapter.stdio_server'
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "harness",
            "repro",
            "--cmd",
            cmd_str,
            "--candidate",
            str(STARTER_KIT_DIR / "candidates" / "candidate_01"),
            "--script",
            str(STARTER_KIT_DIR / "examples" / "scripts" / "demo_script.json"),
            "--mode",
            "ai_only",
            "--out",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_harness_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout[-800:]}"
    repro_data = json.loads((out_dir / "repro.json").read_text(encoding="utf-8"))
    assert repro_data == {"identical": True, "exit_code": 0, "differences": []}
    r1 = json.loads((out_dir / "run1" / "report.json").read_text(encoding="utf-8"))
    r2 = json.loads((out_dir / "run2" / "report.json").read_text(encoding="utf-8"))
    assert r1 == r2


def test_v11_nondeterminism_is_detected_by_harness_repro(tmp_path: Path) -> None:
    """Simulated V-11 nondeterministic copilot causes harness repro to exit 1 with identical: false."""
    flaky_mod = tmp_path / "flaky_copilot.py"
    counter_file = tmp_path / "run_counter.txt"
    flaky_mod.write_text(
        f"""
from pathlib import Path
from ai_interviewer.copilot import AuthentIQCopilot

_COUNTER = Path({str(counter_file)!r})

class FlakyCopilot(AuthentIQCopilot):
    def __init__(self):
        super().__init__()
        n = int(_COUNTER.read_text()) + 1 if _COUNTER.exists() else 1
        _COUNTER.write_text(str(n))
        self._run_idx = n

    def suggest(self):
        res = super().suggest()
        if res.get("question"):
            res = dict(res, question=f"{{res['question']}} [run={{self._run_idx}}]")
        return res
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "repro_flaky"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "harness",
            "repro",
            "--class",
            f"{flaky_mod}:FlakyCopilot",
            "--candidate",
            str(STARTER_KIT_DIR / "candidates" / "candidate_01"),
            "--script",
            str(STARTER_KIT_DIR / "examples" / "scripts" / "demo_script.json"),
            "--mode",
            "ai_only",
            "--out",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=_harness_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 1
    repro_data = json.loads((out_dir / "repro.json").read_text(encoding="utf-8"))
    assert repro_data["identical"] is False
    assert repro_data["exit_code"] == 1
    assert any(d["where"].startswith("suggest#") for d in repro_data["differences"])


def test_harness_rank_repeatability_and_class_repro(tmp_path: Path) -> None:
    """Official harness rank produces identical ranking.json across repeated invocations."""
    runner_mod, systems_mod, _ = _import_kit_modules()
    script_path = STARTER_KIT_DIR / "examples" / "scripts" / "demo_script.json"
    shared_jd = STARTER_KIT_DIR / "candidates" / "candidate_01" / "job_description.md"

    run_a = tmp_path / "run_c01"
    run_b = tmp_path / "run_c02"
    runner_mod.run_interview(
        lambda d, _r: (systems_mod.ClassSystem(copilot=AuthentIQCopilot()), d),
        "class",
        candidate=str(STARTER_KIT_DIR / "candidates" / "candidate_01"),
        script=str(script_path),
        out_dir=str(run_a),
        interview_mode="copilot",
        job_description=str(shared_jd),
    )
    runner_mod.run_interview(
        lambda d, _r: (systems_mod.ClassSystem(copilot=AuthentIQCopilot()), d),
        "class",
        candidate=str(STARTER_KIT_DIR / "candidates" / "candidate_02"),
        script=str(script_path),
        out_dir=str(run_b),
        interview_mode="copilot",
        job_description=str(shared_jd),
    )

    rank1_dir = tmp_path / "rank1"
    rank2_dir = tmp_path / "rank2"
    res1 = runner_mod.rank_candidates(
        lambda d, _r: (systems_mod.ClassSystem(copilot=AuthentIQCopilot()), d),
        "class",
        [str(run_a), str(run_b)],
        out_dir=str(rank1_dir),
    )
    res2 = runner_mod.rank_candidates(
        lambda d, _r: (systems_mod.ClassSystem(copilot=AuthentIQCopilot()), d),
        "class",
        [str(run_a), str(run_b)],
        out_dir=str(rank2_dir),
    )
    assert res1.exit_code == 0 and res2.exit_code == 0
    assert (rank1_dir / "ranking.json").read_text(encoding="utf-8") == (rank2_dir / "ranking.json").read_text(encoding="utf-8")
