"""Unit tests for the shared real-model runtime configuration helper."""

from __future__ import annotations

import pytest

from ai_interviewer.llm_gateway import RuntimeConfig
from tests.unit.real_model_helpers import (
    DEFAULT_REAL_MODEL_FLASH_ATTN,
    DEFAULT_REAL_MODEL_N_CTX,
    build_real_model_runtime_config,
    parse_real_model_flash_attn,
    parse_real_model_n_ctx,
)


def test_real_model_runtime_config_defaults_to_4096_without_changing_global_default() -> None:
    assert RuntimeConfig().n_ctx is None
    assert RuntimeConfig().flash_attn is None
    cfg = build_real_model_runtime_config("/tmp/model.gguf", environ={})
    assert cfg.backend == "llama_cpp"
    assert cfg.model_path == "/tmp/model.gguf"
    assert cfg.n_ctx == DEFAULT_REAL_MODEL_N_CTX == 4096
    assert cfg.flash_attn is DEFAULT_REAL_MODEL_FLASH_ATTN is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("true", True),
        ("1", True),
        ("false", False),
        ("0", False),
    ],
)
def test_parse_real_model_flash_attn_accepts_valid_overrides(raw: str, expected: bool) -> None:
    assert parse_real_model_flash_attn({"AUTHENTIQ_FLASH_ATTN": raw}) is expected


def test_parse_real_model_flash_attn_rejects_invalid_override() -> None:
    with pytest.raises(ValueError, match="AUTHENTIQ_FLASH_ATTN"):
        parse_real_model_flash_attn({"AUTHENTIQ_FLASH_ATTN": "enabled"})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4096", 4096),
        ("8192", 8192),
        (" 2048 ", 2048),
        ("+1024", 1024),
        ("256", 256),
    ],
)
def test_parse_real_model_n_ctx_accepts_valid_overrides(raw: str, expected: int) -> None:
    assert parse_real_model_n_ctx({"AUTHENTIQ_N_CTX": raw}) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "512.5",
        "1e3",
        "abc",
        "true",
        "255",
        "0",
        "-512",
    ],
)
def test_parse_real_model_n_ctx_rejects_invalid_overrides(raw: str) -> None:
    with pytest.raises(ValueError, match="AUTHENTIQ_N_CTX"):
        parse_real_model_n_ctx({"AUTHENTIQ_N_CTX": raw})
