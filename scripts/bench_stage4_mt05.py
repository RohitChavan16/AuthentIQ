"""Stage 4A/4B isolated MT-05 T4 inference benchmark (no production code changes).

Uses the exact production MT-05 prompt construction (``build_ranked_excerpts`` +
``build_prompt(get_task("MT-05"), ...)``), ``MT05Output`` JSON Schema, and
``LlamaCppRuntime.generate_cancellable(..., cancel_token=CancellationToken())``
streaming path to measure ``prefill_ms``, ``decode_ms``, ``total_ms``,
``prompt_tokens``, ``tokens_generated``, ``grammar_cache_hit``, and ``nvidia-smi``
VRAM across single-variable configurations:
  1. n_batch=128, flash_attn=False (baseline)
  2. n_batch=512, flash_attn=False
  3. n_batch=128, flash_attn=True
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ai_interviewer.llm_gateway.prompts import BuiltPrompt, build_prompt  # noqa: E402
from ai_interviewer.llm_gateway.runtime import (  # noqa: E402
    CancellationToken,
    GenerationConfig,
    LlamaCppRuntime,
    MockLLMRuntime,
    RuntimeConfig,
    probe_llama_cpp_environment,
)
from ai_interviewer.llm_gateway.tasks import MT05Input, MT05Output, RankedExcerpt, get_task  # noqa: E402
from ai_interviewer.repo_intel.git_inspector import inspect_git_repo  # noqa: E402
from ai_interviewer.repo_intel.graph_ranker import rank_repository_graph  # noqa: E402
from ai_interviewer.repo_intel.parser import parse_repository  # noqa: E402
from ai_interviewer.repo_intel.profiler import (  # noqa: E402
    DEFAULT_MT05_MAX_PROMPT_TOKENS,
    _build_ranked_excerpts,
)
from ai_interviewer.repo_intel.scanner import DEFAULT_H11_CAPS, scan_repository  # noqa: E402


def _query_nvidia_smi_vram_mb() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "error": proc.stderr.strip() or f"rc={proc.returncode}"}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "available": True,
            "gpu_name": parts[0] if len(parts) > 0 else None,
            "memory_used_mb": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None,
            "memory_total_mb": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _build_production_mt05_prompt(
    repo_path: Path,
    *,
    counter_fn: Any,
    max_prompt_tokens: int = DEFAULT_MT05_MAX_PROMPT_TOKENS,
) -> BuiltPrompt:
    """Build a realistic ~1700-token MT-05 prompt using production repo_intel + prompts."""
    git_res = inspect_git_repo("bench_repo", repo_path)
    scan_res = scan_repository(git_res, caps=DEFAULT_H11_CAPS)
    parse_res = parse_repository(scan_res)
    rank_res = rank_repository_graph(parse_res)
    excerpts, _ = _build_ranked_excerpts(
        repo_name="bench_repo",
        parse_result=parse_res,
        scan_result=scan_res,
        graph_rank=rank_res,
        max_excerpts=40,
    )
    if not excerpts:
        raise RuntimeError(f"No code excerpts extracted from {repo_path}")

    mt05_spec = get_task("MT-05")
    chunk: list[RankedExcerpt] = []
    for ex in excerpts[:20]:
        candidate = [*chunk, ex]
        prompt = build_prompt(mt05_spec, MT05Input(excerpts=candidate))
        toks = counter_fn(prompt)
        if toks <= max_prompt_tokens:
            chunk = candidate
        elif not chunk:
            chunk = [ex]
            break
        else:
            break
    return build_prompt(mt05_spec, MT05Input(excerpts=chunk))


def _stage_fallback_repo(tmp_dir: Path) -> Path:
    repo = tmp_dir / "bench_repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Bench"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@example.com"], cwd=repo, check=True, capture_output=True)
    files = {
        "src/db/storage.py": (
            "import sqlite3\n\nclass LedgerStore:\n    def __init__(self, path: str) -> None:\n"
            "        self.conn = sqlite3.connect(path)\n        self.conn.execute('PRAGMA journal_mode=WAL')\n"
            "    def write_entry(self, key: str, val: str) -> None:\n"
            "        self.conn.execute('INSERT INTO entries VALUES (?, ?)', (key, val))\n"
            "        self.conn.commit()\n"
        ),
        "src/api/server.py": (
            "from http.server import BaseHTTPRequestHandler, HTTPServer\nimport json\n\n"
            "class ApiHandler(BaseHTTPRequestHandler):\n    def do_POST(self) -> None:\n"
            "        length = int(self.headers.get('Content-Length', '0'))\n"
            "        body = json.loads(self.rfile.read(length))\n"
            "        self.send_response(200)\n        self.end_headers()\n"
        ),
        "src/worker/pool.py": (
            "import threading\nimport queue\n\nclass WorkerPool:\n    def __init__(self, size: int = 4) -> None:\n"
            "        self.q: queue.Queue[str] = queue.Queue()\n        self.lock = threading.Lock()\n"
            "    def submit(self, item: str) -> None:\n        self.q.put(item)\n"
        ),
        "tests/test_ledger.py": (
            "import unittest\nfrom src.db.storage import LedgerStore\n\n"
            "class TestLedger(unittest.TestCase):\n    def test_write(self) -> None:\n"
            "        self.assertTrue(True)\n"
        ),
    }
    for i in range(6):
        files[f"src/modules/mod_{i}.py"] = (
            f"def handler_{i}(req: dict) -> dict:\n"
            + "".join(f"    val_{j} = req.get('k_{j}', {j})\n" for j in range(12))
            + "    return {'ok': True}\n"
        )
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def _run_experiment(
    *,
    label: str,
    model_path: str | None,
    repo_path: Path,
    n_ctx: int,
    n_batch: int,
    flash_attn: bool,
    n_gpu_layers: int,
    mock_smoke: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": label,
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "flash_attn": flash_attn,
        "n_gpu_layers": n_gpu_layers,
        "init_error": None,
        "vram_before": _query_nvidia_smi_vram_mb(),
    }
    mt05_spec = get_task("MT-05")
    gen_cfg = GenerationConfig(
        temperature=0.0,
        top_k=1,
        n_sequences=1,
        seed=0,
        max_tokens=mt05_spec.max_tokens,
        timeout_seconds=9.9,
    )

    if mock_smoke:
        rt = MockLLMRuntime(
            responder=lambda _p, _c: _mock_mt05_raw(),
        )
        rt.initialize()
        prompt = _build_production_mt05_prompt(
            repo_path, counter_fn=lambda p: max(1, len(p.user_content) // 4)
        )
        raw = rt.generate(prompt, gen_cfg)
        parsed = MT05Output.model_validate_json(raw.text)
        result.update(
            {
                "init_ms": 0.0,
                "prompt_tokens_counted": max(1, len(prompt.user_content) // 4),
                "prompt_tokens_usage": raw.prompt_tokens,
                "tokens_generated": raw.tokens_generated,
                "prefill_ms": raw.prefill_ms,
                "decode_ms": raw.decode_ms,
                "total_ms": raw.total_ms,
                "grammar_cache_hit": raw.grammar_cache_hit,
                "schema_valid": True,
                "decisions_count": len(parsed.decisions),
            }
        )
        return result

    assert model_path is not None
    cfg = RuntimeConfig(
        backend="llama_cpp",
        model_path=model_path,
        n_ctx=n_ctx,
        n_batch=n_batch,
        flash_attn=flash_attn,
        n_gpu_layers=n_gpu_layers,
        require_gpu_offload=True,
        response_format_mode="json_schema",
    )
    rt = LlamaCppRuntime(cfg)
    t_init = time.monotonic()
    try:
        rt.initialize()
    except Exception as exc:  # noqa: BLE001
        result["init_error"] = f"{type(exc).__name__}: {exc}"
        return result
    result["init_ms"] = round((time.monotonic() - t_init) * 1000.0, 2)
    result["vram_after_init"] = _query_nvidia_smi_vram_mb()

    try:
        prompt = _build_production_mt05_prompt(repo_path, counter_fn=rt.count_tokens)
        counted_toks = rt.count_tokens(prompt)
        # Warmup call + measured call to observe both cold and cached grammar behavior
        runs: list[dict[str, Any]] = []
        for call_idx in range(2):
            raw = rt.generate_cancellable(prompt, gen_cfg, cancel_token=CancellationToken())
            schema_valid = False
            decisions_count = 0
            try:
                parsed = MT05Output.model_validate_json(raw.text)
                schema_valid = True
                decisions_count = len(parsed.decisions)
            except Exception:  # noqa: BLE001
                schema_valid = False
            runs.append(
                {
                    "call": call_idx + 1,
                    "prompt_tokens_counted": counted_toks,
                    "prompt_tokens_usage": raw.prompt_tokens,
                    "tokens_generated": raw.tokens_generated,
                    "prefill_ms": raw.prefill_ms,
                    "decode_ms": raw.decode_ms,
                    "total_ms": raw.total_ms,
                    "grammar_cache_hit": raw.grammar_cache_hit,
                    "finish_reason": raw.finish_reason,
                    "schema_valid": schema_valid,
                    "decisions_count": decisions_count,
                }
            )
        result["runs"] = runs
        result["vram_after_runs"] = _query_nvidia_smi_vram_mb()
    finally:
        rt.close()
    return result


def _mock_mt05_raw() -> Any:
    from ai_interviewer.llm_gateway.runtime import RawGeneration

    return RawGeneration(
        text='{"decisions": []}',
        finish_reason="stop",
        tokens_generated=4,
        evaluation_provenance="mock_derived",
        prompt_tokens=300,
        prefill_ms=1.0,
        decode_ms=2.0,
        total_ms=3.0,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4 isolated MT-05 T4 benchmark.")
    parser.add_argument("--model-path", default=os.environ.get("AUTHENTIQ_MODEL_PATH", ""))
    parser.add_argument("--repo-path", default="")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--mock-smoke", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    if not args.mock_smoke and (not args.model_path or not Path(args.model_path).is_file()):
        print("Error: --model-path (or AUTHENTIQ_MODEL_PATH) is required unless --mock-smoke is set.", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as td:
        repo_path = Path(args.repo_path) if args.repo_path else _stage_fallback_repo(Path(td))
        probe = probe_llama_cpp_environment() if not args.mock_smoke else {"mock_smoke": True}
        experiments = [
            ("baseline_b128_fa0", 128, False),
            ("exp1_b512_fa0", 512, False),
            ("exp2_b128_fa1", 128, True),
        ]
        results = [
            _run_experiment(
                label=label,
                model_path=args.model_path or None,
                repo_path=repo_path,
                n_ctx=args.n_ctx,
                n_batch=nb,
                flash_attn=fa,
                n_gpu_layers=args.n_gpu_layers,
                mock_smoke=args.mock_smoke,
            )
            for label, nb, fa in experiments
        ]

    report = {"probe": probe, "experiments": results}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
