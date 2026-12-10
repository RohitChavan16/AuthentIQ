"""Runtime abstraction, stdout/stderr isolation, and deterministic mock runtime.

Real local inference engine selection and model configuration (D-M1..D-M7)
remain ``Open`` until T4 GPU experiments E-01..E-05 are completed. The real
runtime loader therefore stays behind an explicit pending boundary
(``RuntimeUnavailableError``) while ``MockLLMRuntime`` provides deterministic,
offline execution for Phase 1 development and unit testing.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import Literal

from pydantic import Field, model_validator

from ai_interviewer.llm_gateway.prompts import BuiltPrompt
from ai_interviewer.models import _StrictModel

_BLOCK_HEADER_RE = re.compile(
    r'^\[UNTRUSTED_DATA label="(?P<label>[^"]+)" source="(?P<source>[^"]+)" '
    r'bytes=\d+ chars=\d+\]$'
)


class RuntimeCrashError(RuntimeError):
    """Raised when the underlying inference runtime crashes or errors."""


class RuntimeTimeoutError(RuntimeError):
    """Raised when a generation call exceeds the gateway timeout budget."""


class RuntimeUnavailableError(RuntimeError):
    """Raised when an unapproved/unconfigured real local runtime is requested."""


class _DynamicStderrHandler(logging.StreamHandler):
    """StreamHandler that always writes to the current ``sys.stderr``."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, _value: object) -> None:
        return


def get_gateway_logger() -> logging.Logger:
    """Return the gateway logger configured strictly for ``stderr``."""
    logger = logging.getLogger("ai_interviewer.llm_gateway")
    if not any(isinstance(h, _DynamicStderrHandler) for h in logger.handlers):
        handler = _DynamicStderrHandler()
        handler.setFormatter(
            logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


_STDOUT_REDIR_LOCK = threading.RLock()
_FD_REDIR_DEPTH = 0
_SAVED_STDOUT_FD: int | None = None
_SAVED_TARGET_FD = -1


@contextlib.contextmanager
def redirect_stdout_to_stderr() -> Iterator[None]:
    """Thread-safe, refcounted redirect of ``sys.stdout`` and OS fd 1 to ``stderr``.

    Prevents native/C-level runtime initialization or debug output from
    contaminating the harness JSON-lines ``stdout`` channel (CON-10) even across
    nested calls or timed-out daemon worker threads.
    """
    global _FD_REDIR_DEPTH, _SAVED_STDOUT_FD, _SAVED_TARGET_FD
    entered_fd = False
    changed_py_stdout = False
    prev_sys_stdout = sys.stdout
    bound_stderr = sys.stderr

    with _STDOUT_REDIR_LOCK:
        prev_sys_stdout = sys.stdout
        bound_stderr = sys.stderr
        if _FD_REDIR_DEPTH > 0 and _SAVED_STDOUT_FD is not None:
            _FD_REDIR_DEPTH += 1
            entered_fd = True
        else:
            stdout_fd = -1
            stderr_fd = -1
            try:
                stdout_fd = prev_sys_stdout.fileno()
                stderr_fd = bound_stderr.fileno()
            except (AttributeError, io.UnsupportedOperation, ValueError):
                stdout_fd = -1
                stderr_fd = -1

            if stdout_fd >= 0 and stderr_fd >= 0 and stdout_fd != stderr_fd:
                prev_sys_stdout.flush()
                bound_stderr.flush()
                _SAVED_TARGET_FD = stdout_fd
                _SAVED_STDOUT_FD = os.dup(stdout_fd)
                os.dup2(stderr_fd, stdout_fd)
                _FD_REDIR_DEPTH = 1
                entered_fd = True

        changed_py_stdout = prev_sys_stdout is not bound_stderr
        if changed_py_stdout:
            sys.stdout = bound_stderr  # type: ignore[assignment]

    try:
        yield
    finally:
        with _STDOUT_REDIR_LOCK:
            if changed_py_stdout and sys.stdout is bound_stderr:
                sys.stdout = prev_sys_stdout
            if entered_fd:
                _FD_REDIR_DEPTH -= 1
                if (
                    _FD_REDIR_DEPTH == 0
                    and _SAVED_STDOUT_FD is not None
                    and _SAVED_TARGET_FD >= 0
                ):
                    saved_fd = _SAVED_STDOUT_FD
                    target_fd = _SAVED_TARGET_FD
                    _SAVED_STDOUT_FD = None
                    _SAVED_TARGET_FD = -1
                    try:
                        sys.stderr.flush()
                    except Exception:
                        pass
                    try:
                        os.dup2(saved_fd, target_fd)
                    finally:
                        os.close(saved_fd)


class GenerationConfig(_StrictModel):
    """Centralized greedy single-sequence generation parameters (04 §5)."""

    temperature: float = 0.0
    top_k: int = 1
    n_sequences: int = 1
    seed: int = 0
    max_tokens: int = Field(default=512, ge=1, le=2048)
    timeout_seconds: float = Field(default=9.0, gt=0.0, lt=10.0)

    @model_validator(mode="after")
    def _enforce_deterministic_policy(self) -> GenerationConfig:
        if self.temperature != 0.0:
            raise ValueError("Greedy decoding requires temperature == 0.0")
        if self.top_k != 1:
            raise ValueError("Greedy decoding requires top_k == 1")
        if self.n_sequences != 1:
            raise ValueError("Single-sequence policy requires n_sequences == 1")
        if not (0.0 < self.timeout_seconds < 10.0):
            raise ValueError("Gateway timeout_seconds must satisfy 0 < timeout < 10.0")
        return self


class RawGeneration(_StrictModel):
    """Unvalidated raw text generation returned by an ``LLMRuntime``."""

    text: str
    finish_reason: Literal["stop", "length", "error"]
    tokens_generated: int = Field(default=0, ge=0)


class RuntimeConfig(_StrictModel):
    """Configuration boundary for future T4 runtime integration (D-M1..D-M7)."""

    backend: Literal["mock", "pending_local"] = "mock"
    model_path: str | None = None
    model_sha256: str | None = None
    quantization: str | None = None
    n_ctx: int | None = Field(default=None, ge=256)


class LLMRuntime(ABC):
    """Abstract runtime interface separating gateway logic from inference engines."""

    @property
    @abstractmethod
    def runtime_id(self) -> str:
        """Stable identifier of the runtime backend/configuration."""

    @abstractmethod
    def initialize(self) -> None:
        """Initialize runtime resources (called under stdout isolation)."""

    @abstractmethod
    def restart(self) -> None:
        """Tear down and reinitialize runtime resources after a crash."""

    @abstractmethod
    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        """Run single-sequence greedy generation for *prompt*."""

    @abstractmethod
    def close(self) -> None:
        """Release runtime resources cleanly."""


def _parse_prompt_blocks(user_content: str) -> list[tuple[str, str]]:
    """Extract (label, escaped_data) pairs from a BuiltPrompt's user_content."""
    lines = user_content.splitlines()
    blocks: list[tuple[str, str]] = []
    idx = 0
    while idx < len(lines):
        match = _BLOCK_HEADER_RE.match(lines[idx])
        if match and idx + 1 < len(lines) and lines[idx + 1].startswith("data="):
            blocks.append((match.group("label"), lines[idx + 1][5:]))
            idx += 2
        else:
            idx += 1
    return blocks


def _unescape_mock_preview(escaped: str) -> str:
    """Undo basic escape sequences for deterministic mock fixture extraction."""
    return (
        escaped.replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace("\\\\", "\\")
    )


class MockLLMRuntime(LLMRuntime):
    """Deterministic, offline mock runtime for local development and unit tests."""

    def __init__(
        self,
        responder: Callable[[BuiltPrompt, GenerationConfig], RawGeneration] | None = None,
    ) -> None:
        self._responder = responder
        self._initialized = False
        self.init_count = 0
        self.restart_count = 0
        self.generate_count = 0

    @property
    def runtime_id(self) -> str:
        return "mock-deterministic-v1"

    def initialize(self) -> None:
        self._initialized = True
        self.init_count += 1

    def restart(self) -> None:
        self._initialized = False
        self.restart_count += 1
        self.initialize()

    def close(self) -> None:
        self._initialized = False

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if not self._initialized:
            self.initialize()
        self.generate_count += 1
        if self._responder is not None:
            return self._responder(prompt, config)

        blocks = _parse_prompt_blocks(prompt.user_content)
        payload = self._build_deterministic_payload(prompt.task_id, blocks)
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        token_est = min(config.max_tokens, max(1, len(text) // 4))
        return RawGeneration(text=text, finish_reason="stop", tokens_generated=token_est)

    @staticmethod
    def _build_deterministic_payload(
        task_id: str,
        blocks: list[tuple[str, str]],
    ) -> dict[str, object]:
        by_label = dict(blocks)
        if task_id == "MT-01":
            raw = _unescape_mock_preview(by_label.get("scrubbed_resume_sections", "")).strip()
            if not raw:
                return {"projects": []}
            first_line = next((ln.strip(" #-") for ln in raw.splitlines() if ln.strip()), "Project")
            return {
                "projects": [
                    {
                        "name": first_line[:80] or "Project",
                        "technologies": ["python"],
                        "bullets": [first_line],
                    }
                ]
            }
        if task_id == "MT-02":
            bullet = _unescape_mock_preview(by_label.get("bullet_text", "")).strip()
            if not bullet:
                return {"claims": []}
            return {"claims": [{"claim_type": "feature", "quote": bullet}]}
        if task_id == "MT-03":
            excerpt_ids = [
                lbl.split(":", 1)[1]
                for lbl, _ in blocks
                if lbl.startswith("excerpt[") and ":" in lbl
            ]
            if excerpt_ids:
                return {"label": "supports", "excerpt_id": excerpt_ids[0]}
            return {"label": "not_found", "excerpt_id": None}
        if task_id == "MT-04":
            jd = _unescape_mock_preview(by_label.get("jd_text", "")).strip()
            lines = [ln.strip(" -*") for ln in jd.splitlines() if ln.strip().startswith(("-", "*"))]
            reqs = [
                {"quote": ln, "skills": ["python"], "assessable": True}
                for ln in lines[:10]
                if ln
            ]
            return {"requirements": reqs}
        if task_id == "MT-05":
            excerpt_ids = [
                lbl.split(":", 1)[1]
                for lbl, _ in blocks
                if lbl.startswith("excerpt[") and ":" in lbl
            ]
            if excerpt_ids:
                return {
                    "decisions": [
                        {
                            "decision_kind": "architecture_pattern",
                            "excerpt_id": excerpt_ids[0],
                            "identifier_desc": "core_handler",
                        }
                    ]
                }
            return {"decisions": []}
        if task_id == "MT-06":
            return {"area": "understanding", "level": 2, "identifiers": []}
        if task_id == "MT-07":
            excerpt_ids = [
                lbl.split(":", 1)[1]
                for lbl, _ in blocks
                if lbl.startswith("excerpt[") and ":" in lbl
            ]
            if excerpt_ids:
                return {
                    "facts": [
                        {
                            "text": "Explains core execution path shown in excerpt.",
                            "excerpt_ids": [excerpt_ids[0]],
                        }
                    ]
                }
            return {"facts": []}
        if task_id == "MT-08":
            fact_ids = [
                lbl.split(":", 1)[1]
                for lbl, _ in blocks
                if lbl.startswith("checklist[") and ":" in lbl
            ]
            answer = _unescape_mock_preview(by_label.get("candidate_answer", "")).strip()
            status = "covered" if answer else "absent"
            specificity = "specific_correct" if answer else "no_answer"
            return {
                "fact_results": [{"fact_id": fid, "status": status} for fid in fact_ids],
                "specificity": specificity,
                "manipulation_flags": [],
            }
        if task_id == "MT-09":
            answer = _unescape_mock_preview(by_label.get("candidate_answer", "")).strip()
            if not answer:
                return {"assertions": []}
            return {"assertions": [{"text": answer[:120], "kind": "behavior"}]}
        raise KeyError(f"Unsupported mock task ID: {task_id!r}")


def create_runtime(config: RuntimeConfig | None = None) -> LLMRuntime:
    """Create an ``LLMRuntime`` from *config*, gating unresolved T4 backends."""
    cfg = config or RuntimeConfig()
    if cfg.backend == "mock":
        return MockLLMRuntime()
    raise RuntimeUnavailableError(
        "Real local runtime loader is pending T4 experiments E-01..E-05 and "
        "approval of D-M1..D-M7."
    )


__all__ = [
    "GenerationConfig",
    "LLMRuntime",
    "MockLLMRuntime",
    "RawGeneration",
    "RuntimeConfig",
    "RuntimeCrashError",
    "RuntimeTimeoutError",
    "RuntimeUnavailableError",
    "create_runtime",
    "get_gateway_logger",
    "redirect_stdout_to_stderr",
]
