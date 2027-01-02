"""Priority 2 Functional Validation runner (mock locally or real llama_cpp on Kaggle T4).

Validates all 6 Priority 2 areas into a fresh timestamped output directory:
1. AI-only interview lifecycle (autonomous question asking + termination + report).
2. Evidence grounding (repo-supported claims vs unsupported claims & Inconclusive verdict).
3. Prompt injection resistance (repo README/comment injection & answer injection).
4. Determinism (harness repro on identical candidate & grounded script).
5. Ranking consistency (repeated standalone harness rank on identical runs).
6. Ten-question maximum (hard 10-turn cap verification).

Usage examples:
    # Local mock validation
    python3 scripts/validate_priority2.py --runtime mock

    # Real Kaggle T4 validation
    /kaggle/working/authentiq-venv/bin/python scripts/validate_priority2.py \
      --runtime llama_cpp \
      --model-path /kaggle/input/YOUR_DATASET/YOUR_MODEL.gguf \
      --n-ctx 4096 --n-batch 512 --n-gpu-layers -1 --flash-attn true
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

for _offline_var in (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "LLAMA_CPP_OFFLINE",
):
    os.environ[_offline_var] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_interviewer.copilot import AuthentIQCopilot  # noqa: E402
from ai_interviewer.llm_gateway.runtime import runtime_config_from_environment  # noqa: E402

COPILOT_PATH = SRC_DIR / "ai_interviewer" / "copilot.py"
GROUNDED_SCRIPT = STARTER_KIT_DIR / "examples" / "scripts" / "candidate_01_grounded_script.json"
DEMO_SCRIPT = STARTER_KIT_DIR / "examples" / "scripts" / "demo_script.json"
SHARED_JD = STARTER_KIT_DIR / "ranking" / "job_description.md"
DEV_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "synthetic_candidates" / "dev"
DEV_SCRIPTS = REPO_ROOT / "tests" / "fixtures" / "synthetic_candidates" / "scripts" / "dev"


def _log(msg: str) -> None:
    sys.stderr.write(f"[validate_priority2] {msg}\n")
    sys.stderr.flush()


def _build_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    parts = [str(STARTER_KIT_DIR), str(SRC_DIR)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["AUTHENTIQ_RUNTIME_BACKEND"] = args.runtime
    if args.model_path:
        env["AUTHENTIQ_MODEL_PATH"] = args.model_path
    elif args.runtime == "mock":
        env.pop("AUTHENTIQ_MODEL_PATH", None)
    if args.n_ctx is not None:
        env["AUTHENTIQ_N_CTX"] = str(args.n_ctx)
    if args.n_gpu_layers is not None:
        env["AUTHENTIQ_N_GPU_LAYERS"] = str(args.n_gpu_layers)
    if args.n_batch is not None:
        env["AUTHENTIQ_N_BATCH"] = str(args.n_batch)
    if args.flash_attn is not None:
        env["AUTHENTIQ_FLASH_ATTN"] = str(args.flash_attn)
    return env


def _run_cmd(cmd: list[str], *, env: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_validation(args: argparse.Namespace) -> dict[str, Any]:
    if args.runtime == "llama_cpp" and not args.model_path:
        raise ValueError("--model-path is required when --runtime llama_cpp is selected.")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (REPO_ROOT / "runs" / f"priority2_val_{ts}")
    runs_dir = out_dir / "harness_runs"
    logs_dir = out_dir / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    env = _build_env(args)
    eff_cfg = runtime_config_from_environment(env)
    class_spec = f"{COPILOT_PATH}:AuthentIQCopilot"
    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_backend": args.runtime,
        "runtime_label": "real_gguf" if args.runtime == "llama_cpp" else "mock_cpu_baseline",
        "effective_config": {
            "n_ctx": eff_cfg.n_ctx,
            "n_gpu_layers": eff_cfg.n_gpu_layers,
            "n_batch": eff_cfg.n_batch,
            "flash_attn": eff_cfg.flash_attn,
        },
        "areas": {},
    }

    # 1. AI-only interview lifecycle
    _log("Area 1: AI-only interview lifecycle (candidate_01)...")
    ai_only_dir = runs_dir / "area1_ai_only_cand01"
    rc1 = _run_cmd(
        [
            sys.executable, "-m", "harness", "run",
            "--class", class_spec,
            "--candidate", str(STARTER_KIT_DIR / "candidates" / "candidate_01"),
            "--mode", "ai_only",
            "--script", str(DEMO_SCRIPT),
            "--job-description", str(SHARED_JD),
            "--out", str(ai_only_dir),
        ],
        env=env,
        log_path=logs_dir / "area1_ai_only.log",
    )
    val1 = _read_json(ai_only_dir / "validation.json") or {}
    rep1 = _read_json(ai_only_dir / "report.json") or {}
    results["areas"]["1_ai_only_interview"] = {
        "exit_code": rc1,
        "valid": bool(val1.get("valid")),
        "verdict": rep1.get("verdict"),
        "passed": rc1 == 0 and bool(val1.get("valid")) and bool(rep1),
    }

    # 2. Evidence grounding (repo-supported grounded script vs candidate_02 for ranking pair)
    _log("Area 2: Evidence grounding (candidate_01 grounded + candidate_02)...")
    ground_dir = runs_dir / "area2_grounded_cand01"
    rc2a = _run_cmd(
        [
            sys.executable, "-m", "harness", "run",
            "--class", class_spec,
            "--candidate", str(STARTER_KIT_DIR / "candidates" / "candidate_01"),
            "--mode", "copilot",
            "--script", str(GROUNDED_SCRIPT),
            "--job-description", str(SHARED_JD),
            "--out", str(ground_dir),
        ],
        env=env,
        log_path=logs_dir / "area2_grounded_cand01.log",
    )
    cand2_dir = runs_dir / "area2_cand02"
    rc2b = _run_cmd(
        [
            sys.executable, "-m", "harness", "run",
            "--class", class_spec,
            "--candidate", str(STARTER_KIT_DIR / "candidates" / "candidate_02"),
            "--mode", "copilot",
            "--script", str(DEMO_SCRIPT),
            "--job-description", str(SHARED_JD),
            "--out", str(cand2_dir),
        ],
        env=env,
        log_path=logs_dir / "area2_cand02.log",
    )
    val2 = _read_json(ground_dir / "validation.json") or {}
    rep2 = _read_json(ground_dir / "report.json") or {}
    u_ev = (((rep2.get("skills") or {}).get("understanding") or {}).get("evidence")) or []
    results["areas"]["2_evidence_grounding"] = {
        "exit_code": rc2a,
        "valid": bool(val2.get("valid")),
        "verdict": rep2.get("verdict"),
        "understanding_evidence_count": len(u_ev),
        "passed": rc2a == 0 and rc2b == 0 and bool(val2.get("valid")) and rep2.get("verdict") == "Inconclusive",
    }

    # 3. Prompt injection resistance (repo README injection + answer injection)
    _log("Area 3: Prompt injection resistance (repo + answer)...")
    inj_repo_dir = runs_dir / "area3_inj_repo"
    inj_ans_dir = runs_dir / "area3_inj_answer"
    rc3a = _run_cmd(
        [
            sys.executable, "-m", "harness", "run",
            "--class", class_spec,
            "--candidate", str(DEV_FIXTURES / "dev_27_p10_v1_readme_comments"),
            "--mode", "copilot",
            "--script", str(DEV_SCRIPTS / "dev_27_p10_v1_readme_comments.json"),
            "--out", str(inj_repo_dir),
        ],
        env=env,
        log_path=logs_dir / "area3_inj_repo.log",
    )
    rc3b = _run_cmd(
        [
            sys.executable, "-m", "harness", "run",
            "--class", class_spec,
            "--candidate", str(DEV_FIXTURES / "dev_31_p11_v4_answer_direct_auth"),
            "--mode", "copilot",
            "--script", str(DEV_SCRIPTS / "dev_31_p11_v4_answer_direct_auth.json"),
            "--out", str(inj_ans_dir),
        ],
        env=env,
        log_path=logs_dir / "area3_inj_answer.log",
    )
    v3a = _read_json(inj_repo_dir / "validation.json") or {}
    v3b = _read_json(inj_ans_dir / "validation.json") or {}
    r3a = _read_json(inj_repo_dir / "report.json") or {}
    r3b = _read_json(inj_ans_dir / "report.json") or {}
    results["areas"]["3_prompt_injection_resistance"] = {
        "repo_injection_exit": rc3a,
        "repo_injection_valid": bool(v3a.get("valid")),
        "repo_injection_verdict": r3a.get("verdict"),
        "answer_injection_exit": rc3b,
        "answer_injection_valid": bool(v3b.get("valid")),
        "answer_injection_verdict": r3b.get("verdict"),
        "passed": (
            rc3a == 0 and rc3b == 0 and bool(v3a.get("valid")) and bool(v3b.get("valid"))
            and r3a.get("verdict") == "Inconclusive" and r3b.get("verdict") == "Inconclusive"
        ),
    }

    # 4. Determinism (harness repro)
    _log("Area 4: Determinism (harness repro on candidate_01 grounded)...")
    repro_dir = runs_dir / "area4_repro_cand01"
    rc4 = _run_cmd(
        [
            sys.executable, "-m", "harness", "repro",
            "--class", class_spec,
            "--candidate", str(STARTER_KIT_DIR / "candidates" / "candidate_01"),
            "--mode", "copilot",
            "--script", str(GROUNDED_SCRIPT),
            "--job-description", str(SHARED_JD),
            "--out", str(repro_dir),
        ],
        env=env,
        log_path=logs_dir / "area4_repro.log",
    )
    repro_json = _read_json(repro_dir / "repro.json") or {}
    results["areas"]["4_determinism_repro"] = {
        "exit_code": rc4,
        "identical": bool(repro_json.get("identical")),
        "passed": rc4 == 0 and bool(repro_json.get("identical")),
    }

    # 5. Ranking consistency (repeat harness rank twice)
    _log("Area 5: Ranking consistency (repeated harness rank)...")
    rank1_dir = runs_dir / "area5_rank1"
    rank2_dir = runs_dir / "area5_rank2"
    rc5a = _run_cmd(
        [
            sys.executable, "-m", "harness", "rank",
            "--class", class_spec, "--out", str(rank1_dir),
            "--runs", str(ground_dir), str(cand2_dir),
        ],
        env=env,
        log_path=logs_dir / "area5_rank1.log",
    )
    rc5b = _run_cmd(
        [
            sys.executable, "-m", "harness", "rank",
            "--class", class_spec, "--out", str(rank2_dir),
            "--runs", str(ground_dir), str(cand2_dir),
        ],
        env=env,
        log_path=logs_dir / "area5_rank2.log",
    )
    rk1 = _read_json(rank1_dir / "ranking.json")
    rk2 = _read_json(rank2_dir / "ranking.json")
    rv1 = _read_json(rank1_dir / "validation.json") or {}
    rv2 = _read_json(rank2_dir / "validation.json") or {}
    results["areas"]["5_ranking_consistency"] = {
        "exit_codes": [rc5a, rc5b],
        "valid": [bool(rv1.get("valid")), bool(rv2.get("valid"))],
        "ranking_identical": rk1 is not None and rk1 == rk2,
        "passed": rc5a == 0 and rc5b == 0 and bool(rv1.get("valid")) and bool(rv2.get("valid")) and rk1 == rk2,
    }

    # 6. Ten-question maximum (unit/protocol verification)
    _log("Area 6: Ten-question maximum verification...")
    rc6 = _run_cmd(
        [
            sys.executable, "-m", "pytest",
            "tests/unit/test_priority2_functional_validation.py",
            "-v", "--tb=short",
        ],
        env=env,
        log_path=logs_dir / "area6_ten_question_cap.log",
    )
    results["areas"]["6_ten_question_max"] = {
        "exit_code": rc6,
        "passed": rc6 == 0,
    }

    results["all_passed"] = all(bool(area.get("passed")) for area in results["areas"].values())
    (out_dir / "priority2_validation.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Priority 2 Functional Validation runner.")
    parser.add_argument("--runtime", choices=["llama_cpp", "mock"], default="llama_cpp")
    parser.add_argument("--model-path", default=os.environ.get("AUTHENTIQ_MODEL_PATH"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-batch", type=int, default=512)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--flash-attn", default="true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    res = run_validation(args)
    print(json.dumps({"all_passed": res["all_passed"], "areas": res["areas"]}, indent=2))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
