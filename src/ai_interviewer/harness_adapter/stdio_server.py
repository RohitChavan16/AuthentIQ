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
from ai_interviewer.llm_gateway.runtime import (
    RuntimeConfig,
    redirect_stdout_to_stderr,
    runtime_config_from_environment,
)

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
