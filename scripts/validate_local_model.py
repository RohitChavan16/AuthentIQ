"""Run one offline, synthetic real-GGUF inference through AuthentiQ's gateway.

This validation uses a fixed, non-candidate MT-06 prompt and exits nonzero for
initialization, inference, fallback, or schema-validation failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_interviewer.llm_gateway import LLMGateway, LlamaCppRuntime, RuntimeConfig
from ai_interviewer.llm_gateway.tasks import MT06Input


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to an already-approved local GGUF")
    parser.add_argument("--sha256", help="Expected model SHA-256")
    parser.add_argument("--cpu", action="store_true", help="Run with n_gpu_layers=0")
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-batch", type=int, default=128)
    args = parser.parse_args()

    config = RuntimeConfig(
        backend="llama_cpp",
        model_path=str(args.model),
        model_sha256=args.sha256,
        n_ctx=args.n_ctx,
        n_batch=args.n_batch,
        n_gpu_layers=0 if args.cpu else -1,
        require_gpu_offload=not args.cpu,
    )
    gateway = LLMGateway(runtime=LlamaCppRuntime(config), owns_runtime=True)
    try:
        gateway.initialize()
        response = gateway.invoke(
            "MT-06",
            MT06Input(question_text="Explain the purpose of a write-ahead log in one sentence."),
        )
        diagnostic = gateway.task_diagnostics[-1]
        result = {
            "runtime_selected": gateway.runtime_identity,
            "runtime_initialized": gateway.runtime_state == "ready",
            "model_sha256_verified": gateway.runtime.model_sha256 is not None
            if isinstance(gateway.runtime, LlamaCppRuntime)
            else False,
            "task_submitted": diagnostic.submitted_to_model,
            "inference_completed": diagnostic.inference_completed,
            "schema_validated": diagnostic.schema_validated,
            "fallback_used": response.fallback_used,
            "output": response.output.model_dump(mode="json"),
        }
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0 if all(
            result[key]
            for key in (
                "runtime_initialized",
                "task_submitted",
                "inference_completed",
                "schema_validated",
            )
        ) and not response.fallback_used else 2
    finally:
        gateway.close()


if __name__ == "__main__":
    raise SystemExit(main())
