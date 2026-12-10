"""Unit and subprocess tests for the stdio JSON-lines server (T-1.5)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.harness_adapter.stdio_server import serve

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def _sample_start_params(tmp_path: Path, mode: str = "copilot") -> dict:
    resume_txt = tmp_path / "resume.txt"
    resume_txt.write_text("Résumé café 🚀", encoding="utf-8")
    jd_md = tmp_path / "jd.md"
    jd_md.write_text("# Requirements\n- Python\n", encoding="utf-8")
    return {
        "resume": {"pdf_path": str(tmp_path / "resume.pdf"), "text_path": str(resume_txt)},
        "repos": [],
        "job_description": {"path": str(jd_md)},
        "build_results": [],
        "mode": mode,
    }


def test_stdio_serve_processes_multiple_utf8_requests_cleanly(tmp_path: Path) -> None:
    """In-memory serve() emits exactly one UTF-8 JSON line per request with clean stdout."""
    requests = [
        {"method": "start", "params": _sample_start_params(tmp_path)},
        {"method": "suggest", "params": {}},
        {"method": "asked", "params": {"question": "Explain café architecture?"}},
        {"method": "record", "params": {"candidate_answer": "Used UTF-8 JSON lines 🚀."}},
        {"method": "notes", "params": {}},
        {"method": "report", "params": {}},
    ]
    raw_in = b"".join(
        json.dumps(req, ensure_ascii=False).encode("utf-8") + b"\n"
        for req in requests
    )
    in_buf = io.BytesIO(raw_in + b"\n")  # includes blank line to verify skip
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    exit_code = serve(
        in_stream=in_buf,
        out_stream=out_buf,
        err_stream=err_buf,
    )
    assert exit_code == 0
    assert err_buf.getvalue() == ""

    lines = out_buf.getvalue().splitlines()
    assert len(lines) == len(requests)
    replies = [json.loads(line.decode("utf-8")) for line in lines]
    assert all("result" in r and "error" not in r for r in replies)
    assert replies[1]["result"]["question"] is None
    assert replies[2]["result"] == {}
    assert replies[3]["result"]["follow_up"] is None
    assert replies[4]["result"] == {"verified": [], "contradicted": [], "unclear": []}
    assert replies[5]["result"]["verdict"] == "Inconclusive"


def test_stdio_redirects_accidental_stdout_prints_to_stderr(tmp_path: Path) -> None:
    """Accidental print() inside a copilot method lands in err_stream, never out_stream."""

    class NoisyCopilot(AuthentIQCopilot):
        def suggest(self):
            print("NOISY_DEBUG_LINE")
            return super().suggest()

    requests = [
        {"method": "start", "params": _sample_start_params(tmp_path)},
        {"method": "suggest", "params": {}},
        {"method": "report", "params": {}},
    ]
    in_buf = io.BytesIO(b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests))
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    exit_code = serve(NoisyCopilot(), in_stream=in_buf, out_stream=out_buf, err_stream=err_buf)
    assert exit_code == 0
    assert "NOISY_DEBUG_LINE" in err_buf.getvalue()
    assert b"NOISY_DEBUG_LINE" not in out_buf.getvalue()
    assert len(out_buf.getvalue().splitlines()) == 3


def test_stdio_malformed_and_fatal_protocol_errors_emit_error_envelope() -> None:
    """Malformed JSON, NaN, unknown method, and invalid state produce {\"error\": {\"message\": ...}}."""
    bad_lines = [
        b"{not valid json\n",
        b'{"method":"suggest","params":{"x":NaN}}\n',
        b'{"method":"unknown_method","params":{}}\n',
        b'{"method":"suggest","params":{}}\n',  # invalid before start()
        b"\xff\xfe\xfd\n",  # invalid UTF-8
    ]
    in_buf = io.BytesIO(b"".join(bad_lines))
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    exit_code = serve(in_stream=in_buf, out_stream=out_buf, err_stream=err_buf)
    assert exit_code == 0

    lines = out_buf.getvalue().splitlines()
    assert len(lines) == len(bad_lines)
    for line in lines:
        obj = json.loads(line.decode("utf-8"))
        assert set(obj.keys()) == {"error"}
        assert isinstance(obj["error"]["message"], str)
        assert obj["error"]["message"].strip()
    assert "Traceback" in err_buf.getvalue()


def test_stdio_subprocess_interview_and_rank_eof_exit_under_10s(tmp_path: Path) -> None:
    """Real stdio_server subprocess handles interview + rank and exits 0 promptly on EOF."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)

    interview_reqs = [
        {"method": "start", "params": _sample_start_params(tmp_path, mode="ai_only")},
        {"method": "suggest", "params": {}},
        {"method": "report", "params": {}},
    ]
    stdin_bytes = b"".join(
        json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n"
        for r in interview_reqs
    )

    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "ai_interviewer.harness_adapter.stdio_server"],
        cwd=str(REPO_ROOT),
        env=env,
        input=stdin_bytes,
        capture_output=True,
        check=False,
    )
    elapsed = time.monotonic() - t0

    assert proc.returncode == 0
    assert elapsed < 10.0
    assert proc.stderr == b""
    out_lines = proc.stdout.splitlines()
    assert len(out_lines) == 3
    parsed = [json.loads(line.decode("utf-8")) for line in out_lines]
    assert parsed[2]["result"]["verdict"] == "Inconclusive"

    # Standalone rank in fresh process without start()
    rank_req = {
        "method": "rank",
        "params": {
            "job_description": {"path": str(tmp_path / "jd.md")},
            "reports": [
                {"candidate": "candidate_01", "report": parsed[2]["result"]},
                {"candidate": "candidate_02", "report": parsed[2]["result"]},
            ],
        },
    }
    rank_proc = subprocess.run(
        [sys.executable, "-m", "ai_interviewer.harness_adapter.stdio_server"],
        cwd=str(REPO_ROOT),
        env=env,
        input=(json.dumps(rank_req).encode("utf-8") + b"\n"),
        capture_output=True,
        check=False,
    )
    assert rank_proc.returncode == 0
    assert rank_proc.stderr == b""
    rank_lines = rank_proc.stdout.splitlines()
    assert len(rank_lines) == 1
    rank_reply = json.loads(rank_lines[0].decode("utf-8"))
    assert [item["candidate"] for item in rank_reply["result"]["ranking"]] == [
        "candidate_01",
        "candidate_02",
    ]


def test_stdio_subprocess_redirects_os_fd1_writes_to_stderr(tmp_path: Path) -> None:
    """Native fd-1 writes inside copilot methods are redirected to stderr, never stdout."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)

    params = _sample_start_params(tmp_path, mode="ai_only")
    req = json.dumps({"method": "start", "params": params}).encode("utf-8") + b"\n"
    code = (
        "import os, sys\n"
        "from ai_interviewer.copilot import AuthentIQCopilot\n"
        "from ai_interviewer.harness_adapter.stdio_server import serve\n"
        "class NativeLeakyCopilot(AuthentIQCopilot):\n"
        "    def start(self, **kwargs):\n"
        "        os.write(1, b'C_LEVEL_FD1_INSIDE_COPILOT\\n')\n"
        "        return super().start(**kwargs)\n"
        "sys.exit(serve(NativeLeakyCopilot()))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        input=req,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert b"C_LEVEL_FD1_INSIDE_COPILOT" not in proc.stdout
    assert b"C_LEVEL_FD1_INSIDE_COPILOT" in proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    assert "result" in json.loads(lines[0].decode("utf-8"))
