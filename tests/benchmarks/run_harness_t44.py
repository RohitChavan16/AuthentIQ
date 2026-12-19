"""Run class-mode harness run/check/repro smoke cases for T-4.4 in both modes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def _run(args: list[str]) -> dict[str, object]:
    completed = subprocess.run(args, text=True, capture_output=True, check=False)
    result: dict[str, object] = {"command": args[2:], "exit_code": completed.returncode}
    if completed.stdout.strip():
        result["stdout"] = completed.stdout.strip()[-1200:]
    if completed.stderr.strip():
        result["stderr"] = completed.stderr.strip()[-1200:]
    if completed.returncode:
        raise RuntimeError(json.dumps(result, ensure_ascii=False))
    return result


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    kit = root / "starter-kit"
    copilot_file = root / "src" / "ai_interviewer" / "copilot.py"
    class_spec = f"{copilot_file}:AuthentIQCopilot"
    candidate = kit / "candidates" / "candidate_01"
    script = kit / "examples" / "scripts" / "demo_script.json"
    report: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="authentiq-t44-harness-") as temp:
        out_root = Path(temp)
        for mode in ("copilot", "ai_only"):
            run_dir = out_root / f"run-{mode}"
            common = [
                sys.executable,
                "-m",
                "harness",
                "--class",
                class_spec,
                "--candidate",
                str(candidate),
                "--mode",
                mode,
                "--script",
                str(script),
            ]
            run_result = _run([*common[:3], "run", *common[3:], "--out", str(run_dir)])
            check_result = _run([sys.executable, "-m", "harness", "check", "--run", str(run_dir)])
            repro_result = _run(
                [*common[:3], "repro", *common[3:], "--out", str(out_root / f"repro-{mode}")]
            )
            latency_path = run_dir / "latency.json"
            latency = json.loads(latency_path.read_text(encoding="utf-8"))
            validation = json.loads((run_dir / "validation.json").read_text(encoding="utf-8"))
            report[mode] = {
                "run": run_result,
                "check": check_result,
                "repro": repro_result,
                "validation": {
                    "problems": len(validation.get("problems", [])),
                    "warnings": len(validation.get("warnings", [])),
                },
                "methods": latency.get("methods", {}),
            }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
