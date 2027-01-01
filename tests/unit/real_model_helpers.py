"""Shared runtime-configuration helper for real-model pytest suites."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

from ai_interviewer.llm_gateway import LLMGateway, LlamaCppRuntime, RuntimeConfig

DEFAULT_REAL_MODEL_N_CTX = 4096
MIN_REAL_MODEL_N_CTX = 256
DEFAULT_REAL_MODEL_FLASH_ATTN = True
_INT_RE = re.compile(r"[+-]?\d+")


def parse_real_model_n_ctx(
    environ: Mapping[str, str] | None = None,
    *,
    default: int = DEFAULT_REAL_MODEL_N_CTX,
) -> int:
    """Resolve and validate ``AUTHENTIQ_N_CTX`` for real-model tests."""
    values = os.environ if environ is None else environ
    raw = values.get("AUTHENTIQ_N_CTX")
    if raw is None:
        return default
    stripped = raw.strip()
    if _INT_RE.fullmatch(stripped) is None:
        raise ValueError(f"AUTHENTIQ_N_CTX must be an integer, got {raw!r}")
    parsed = int(stripped)
    if parsed < MIN_REAL_MODEL_N_CTX:
        raise ValueError(
            f"AUTHENTIQ_N_CTX must be at least {MIN_REAL_MODEL_N_CTX}, got {parsed}"
        )
    return parsed


def parse_real_model_flash_attn(
    environ: Mapping[str, str] | None = None,
    *,
    default: bool = DEFAULT_REAL_MODEL_FLASH_ATTN,
) -> bool:
    """Resolve and validate ``AUTHENTIQ_FLASH_ATTN`` for real-model tests."""
    values = os.environ if environ is None else environ
    raw = values.get("AUTHENTIQ_FLASH_ATTN")
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        "AUTHENTIQ_FLASH_ATTN must be one of true/false, yes/no, on/off, or 1/0"
    )


def build_real_model_runtime_config(
    model_path: str,
    environ: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    """Build a ``RuntimeConfig`` for real-model tests with explicit ``n_ctx``."""
    cleaned_path = model_path.strip()
    if not cleaned_path:
        raise ValueError("AUTHENTIQ_MODEL_PATH must be a non-empty local GGUF path")
    return RuntimeConfig(
        backend="llama_cpp",
        model_path=cleaned_path,
        n_ctx=parse_real_model_n_ctx(environ),
        flash_attn=parse_real_model_flash_attn(environ),
    )


def build_real_model_gateway(
    model_path: str,
    environ: Mapping[str, str] | None = None,
) -> LLMGateway:
    """Create an ``LLMGateway`` owning a ``LlamaCppRuntime`` for real-model tests."""
    cfg = build_real_model_runtime_config(model_path, environ=environ)
    return LLMGateway(runtime=LlamaCppRuntime(cfg), owns_runtime=True)
