"""UTF-8 JSON-lines server for the starter-kit ProcessSystem protocol.

Runtime selection and optional llama.cpp tuning are controlled at process startup
with ``AUTHENTIQ_RUNTIME_*`` environment variables. Unset backend defaults to
development mock mode; see the local runtime documentation for all settings.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from ai_interviewer.copilot import AuthentIQCopilot
from ai_interviewer.harness_adapter.mapper import ensure_json_safe
from ai_interviewer.llm_gateway.runtime import RuntimeConfig, redirect_stdout_to_stderr

METHODS: tuple[str, ...] = (
    "start",
    "suggest",
    "asked",
    "record",
    "notes",
    "report",
    "rank",
)


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"{token} is not allowed in JSON")


def _redact_model_path(text: str, model_path: str | None) -> str:
    if not model_path:
        return text
    for path_form in {model_path, str(Path(model_path)), Path(model_path).as_posix()}:
        if path_form:
            text = text.replace(path_form, "[configured model path]")
    return text


def _format_error_message(
    exc: BaseException, *, model_path: str | None = None
) -> str:
    msg = _redact_model_path(f"{type(exc).__name__}: {exc}", model_path)
    if len(msg) > 2000:
        return msg[:2000] + "... (truncated)"
    return msg


def runtime_config_from_environment(
    environ: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    """Build the runtime configuration for the normal JSON-lines entry point.

    Missing backend keeps the library's mock development default. Explicit
    values are passed to ``RuntimeConfig`` so its closed backend validation is
    authoritative. Model-path validation remains in ``LlamaCppRuntime`` during
    ``start()``, where startup errors use the existing JSON-lines error envelope.
    """
    values = os.environ if environ is None else environ
    backend = values.get("AUTHENTIQ_RUNTIME_BACKEND")
    model_path = values.get("AUTHENTIQ_MODEL_PATH")
    if backend is not None and backend not in {"mock", "llama_cpp"}:
        raise ValueError(
            "AUTHENTIQ_RUNTIME_BACKEND must be 'mock' or 'llama_cpp'"
        )

    def parse_int(name: str, *, minimum: int | None = None) -> int | None:
        raw = values.get(name)
        if raw is None:
            return None
        try:
            # Reject decimal, exponent, and other non-integer spellings explicitly.
            if re.fullmatch(r"[+-]?\d+", raw.strip()) is None:
                raise ValueError
            parsed = int(raw.strip())
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be an integer") from None
        if minimum is not None and parsed < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
        return parsed

    raw_flash_attn = values.get("AUTHENTIQ_FLASH_ATTN")
    flash_attn: bool | None = None
    if raw_flash_attn is not None:
        normalized = raw_flash_attn.strip().lower()
        truthy = {"1", "true", "yes", "on"}
        falsy = {"0", "false", "no", "off"}
        if normalized in truthy:
            flash_attn = True
        elif normalized in falsy:
            flash_attn = False
        else:
            raise ValueError(
                "AUTHENTIQ_FLASH_ATTN must be one of true/false, yes/no, on/off, or 1/0"
            )

    return RuntimeConfig(
        backend=backend or "mock",
        model_path=model_path,
        n_ctx=parse_int("AUTHENTIQ_N_CTX", minimum=256),
        n_gpu_layers=parse_int("AUTHENTIQ_N_GPU_LAYERS", minimum=-1)
        if values.get("AUTHENTIQ_N_GPU_LAYERS") is not None
        else -1,
        n_threads=parse_int("AUTHENTIQ_N_THREADS", minimum=1),
        n_batch=parse_int("AUTHENTIQ_N_BATCH", minimum=1),
        flash_attn=flash_attn,
    )


def _dispatch_request(
    copilot: Any,
    raw_line: bytes,
    err_stream: TextIO,
) -> dict[str, Any]:
    """Parse one UTF-8 JSON-lines request, invoke *copilot*, and build envelope."""
    text = raw_line.decode("utf-8")
    request = json.loads(text, parse_constant=_reject_non_finite_constant)
    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    if "method" not in request or "params" not in request:
        raise ValueError('Request must contain both "method" and "params"')

    method = request["method"]
    params = request["params"]
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"Unknown method: {method!r}")
    if not isinstance(params, dict):
        raise ValueError(f'Request "params" must be an object for {method}')

    target = getattr(copilot, method, None)
    if not callable(target):
        raise AttributeError(f"Copilot has no callable method {method!r}")

    if err_stream is sys.stderr:
        with redirect_stdout_to_stderr():
            result = target(**params)
    else:
        with contextlib.redirect_stdout(err_stream):
            result = target(**params)

    normalized = {} if (method == "asked" and result is None) else result
    if not isinstance(normalized, dict):
        raise TypeError(f"{method} must return a dict, got {type(normalized).__name__}")
    return {"result": ensure_json_safe(normalized)}


def serve(
    copilot: Any | None = None,
    *,
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    err_stream: TextIO | None = None,
) -> int:
    """Process UTF-8 JSON-lines requests until stdin EOF, then exit cleanly with 0."""
    active_copilot = (
        AuthentIQCopilot(runtime_config=runtime_config_from_environment())
        if copilot is None
        else copilot
    )
    stdin_buf = sys.stdin.buffer if in_stream is None else in_stream
    stdout_buf = sys.stdout.buffer if out_stream is None else out_stream
    stderr_txt = sys.stderr if err_stream is None else err_stream

    while True:
        raw_line = stdin_buf.readline()
        if not raw_line:
            break
        if not raw_line.strip():
            continue

        try:
            reply = _dispatch_request(active_copilot, raw_line, stderr_txt)
        except Exception as exc:  # noqa: BLE001 - fatal protocol/method error envelope
            model_path = os.environ.get("AUTHENTIQ_MODEL_PATH")
            trace = _redact_model_path(traceback.format_exc(), model_path)
            stderr_txt.write(trace)
            stderr_txt.flush()
            reply = {
                "error": {
                    "message": _format_error_message(exc, model_path=model_path)
                }
            }

        encoded = (
            json.dumps(
                reply,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        stdout_buf.write(encoded)
        stdout_buf.flush()

    return 0


def main() -> int:
    """CLI entrypoint for ``python -m ai_interviewer.harness_adapter.stdio_server``."""
    return serve()


__all__ = ["METHODS", "main", "runtime_config_from_environment", "serve"]

if __name__ == "__main__":
    raise SystemExit(main())
