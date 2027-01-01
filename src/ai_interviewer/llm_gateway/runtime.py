"""Runtime abstraction, stdout/stderr isolation, and deterministic mock runtime.

Real local inference engine selection and model configuration (D-M1..D-M7)
remain ``Open`` until T4 GPU experiments E-01..E-05 are completed. The real
runtime loader therefore stays behind an explicit pending boundary
(``RuntimeUnavailableError``) while ``MockLLMRuntime`` provides deterministic,
offline execution for Phase 1 development and unit testing.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from ai_interviewer.llm_gateway.prompts import BuiltPrompt
from ai_interviewer.models import _StrictModel
from ai_interviewer.utils.answer_guard import classify_non_substantive_answer
from ai_interviewer.utils.hashing import canonical_json

_BLOCK_HEADER_RE = re.compile(
    r'^\[UNTRUSTED_DATA label="(?P<label>[^"]+)" source="(?P<source>[^"]+)" '
    r'bytes=\d+ chars=\d+\]$'
)


class RuntimeCrashError(RuntimeError):
    """Raised when the underlying inference runtime crashes or errors."""


class RuntimeTimeoutError(RuntimeError):
    """Raised when a generation call exceeds the gateway timeout budget."""


class RuntimeBusyError(RuntimeTimeoutError):
    """Raised when a non-thread-safe runtime context is busy or timed out."""


class RuntimeUnavailableError(RuntimeError):
    """Raised when an unapproved/unconfigured/closed local runtime is requested."""


class ContextOverflowError(ValueError):
    """Raised when ``prompt_tokens + max_tokens > n_ctx`` before generation."""

    def __init__(self, *, prompt_tokens: int, max_tokens: int, n_ctx: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.n_ctx = n_ctx
        super().__init__(
            f"Prompt context overflow: prompt_tokens={prompt_tokens} + "
            f"max_tokens={max_tokens} > n_ctx={n_ctx}"
        )


class TokenizerError(ValueError):
    """Raised when runtime token counting fails during preflight validation."""


RuntimeLifecycleState = Literal[
    "uninitialized",
    "initializing",
    "ready",
    "generating",
    "cancelling",
    "busy_timed_out",
    "restarting",
    "closing",
    "closed",
    "unavailable",
]


class CancellationToken:
    """Thread-safe cooperative cancellation token for generation and shutdown.

    Important: Setting this token signals cooperative runtimes (and future
    ``llama_set_abort_callback`` bindings in Stage B) to stop cleanly. It does
    not forcibly terminate Python threads or native C/C++ kernels on its own.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait up to *timeout* seconds for cancellation to be requested."""
        return self._event.wait(timeout=timeout)

    def register_callback(self, callback: Callable[[], None]) -> None:
        """Register an abort hook invoked immediately if already cancelled."""
        invoke_now = False
        with self._lock:
            if self._event.is_set():
                invoke_now = True
            else:
                self._callbacks.append(callback)
        if invoke_now:
            callback()

    def cancel(self) -> None:
        """Mark cancellation requested and notify registered abort hooks once."""
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:  # noqa: BLE001 - abort callbacks must stay non-fatal
                get_gateway_logger().warning(
                    "Cancellation callback raised an exception", exc_info=True
                )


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
_PY_REDIR_DEPTH = 0
_SAVED_PY_STDOUT: object | None = None
_BOUND_PY_STDERR: object | None = None


def _release_stdout_redirection(*, entered_py: bool, entered_fd: bool) -> None:
    """Decrement active redirection refcounts and restore streams only on final exit."""
    global _FD_REDIR_DEPTH, _SAVED_STDOUT_FD, _SAVED_TARGET_FD
    global _PY_REDIR_DEPTH, _SAVED_PY_STDOUT, _BOUND_PY_STDERR

    if entered_fd or entered_py:
        for stream in (sys.stdout, _BOUND_PY_STDERR, sys.stderr):
            if stream is not None and hasattr(stream, "flush"):
                try:
                    stream.flush()
                except Exception:
                    pass

    if entered_fd:
        _FD_REDIR_DEPTH = max(0, _FD_REDIR_DEPTH - 1)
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
                os.dup2(saved_fd, target_fd)
            finally:
                os.close(saved_fd)

    if entered_py:
        _PY_REDIR_DEPTH = max(0, _PY_REDIR_DEPTH - 1)
        if _PY_REDIR_DEPTH == 0:
            saved_py = _SAVED_PY_STDOUT
            bound_err = _BOUND_PY_STDERR
            _SAVED_PY_STDOUT = None
            _BOUND_PY_STDERR = None
            if saved_py is not None and sys.stdout is bound_err:
                sys.stdout = saved_py  # type: ignore[assignment]


@contextlib.contextmanager
def redirect_stdout_to_stderr() -> Iterator[None]:
    """Thread-safe, refcounted redirect of ``sys.stdout`` and OS fd 1 to ``stderr``.

    Prevents native/C-level runtime initialization or debug output from
    contaminating the harness JSON-lines ``stdout`` channel (CON-10) even across
    nested calls or timed-out daemon worker threads.
    """
    global _FD_REDIR_DEPTH, _SAVED_STDOUT_FD, _SAVED_TARGET_FD
    global _PY_REDIR_DEPTH, _SAVED_PY_STDOUT, _BOUND_PY_STDERR
    entered_fd = False
    entered_py = False

    with _STDOUT_REDIR_LOCK:
        try:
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
                    try:
                        prev_sys_stdout.flush()
                    except Exception:
                        pass
                    try:
                        bound_stderr.flush()
                    except Exception:
                        pass
                    saved_fd = os.dup(stdout_fd)
                    try:
                        os.dup2(stderr_fd, stdout_fd)
                    except Exception:
                        os.close(saved_fd)
                        raise
                    _SAVED_TARGET_FD = stdout_fd
                    _SAVED_STDOUT_FD = saved_fd
                    _FD_REDIR_DEPTH = 1
                    entered_fd = True

            if _PY_REDIR_DEPTH == 0:
                _SAVED_PY_STDOUT = prev_sys_stdout
                _BOUND_PY_STDERR = bound_stderr
                if prev_sys_stdout is not bound_stderr:
                    try:
                        prev_sys_stdout.flush()
                    except Exception:
                        pass
                    sys.stdout = bound_stderr  # type: ignore[assignment]
            elif prev_sys_stdout is not _BOUND_PY_STDERR:
                # An external fixture (e.g. capsys) replaced sys.stdout/sys.stderr
                # while a timed-out daemon worker still held _PY_REDIR_DEPTH > 0.
                _SAVED_PY_STDOUT = prev_sys_stdout
                _BOUND_PY_STDERR = bound_stderr
                if prev_sys_stdout is not bound_stderr:
                    try:
                        prev_sys_stdout.flush()
                    except Exception:
                        pass
                    sys.stdout = bound_stderr  # type: ignore[assignment]
            _PY_REDIR_DEPTH += 1
            entered_py = True
        except Exception:
            _release_stdout_redirection(entered_py=entered_py, entered_fd=entered_fd)
            raise

    try:
        yield
    finally:
        with _STDOUT_REDIR_LOCK:
            _release_stdout_redirection(entered_py=entered_py, entered_fd=entered_fd)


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
    evaluation_provenance: Literal[
        "mock_derived", "runtime_declared", "unverified"
    ] = "unverified"
    prompt_tokens: int | None = Field(default=None, ge=0)
    prefill_ms: float | None = Field(default=None, ge=0.0)
    decode_ms: float | None = Field(default=None, ge=0.0)
    total_ms: float | None = Field(default=None, ge=0.0)
    grammar_cache_hit: bool | None = None


PINNED_LLAMA_CPP_VERSION = "0.3.38"
PINNED_LLAMA_CPP_WRAPPER_COMMIT = "12b4de4141a7419080b451b8254a21abc99fb97f"
PINNED_LLAMA_CPP_CORE_COMMIT = "f5e6915c28f10330885fcb9243a93ae98d3115ab"
_MODEL_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_REMOTE_MODEL_URI_RE = re.compile(r"^(?:https?|hf|s3|gs|ftp)://", re.IGNORECASE)


class RuntimeConfig(_StrictModel):
    """Configuration boundary for local mock and T4 llama.cpp runtime integration (D-M1..D-M7)."""

    backend: Literal["mock", "pending_local", "llama_cpp"] = "mock"
    model_path: str | None = None
    model_sha256: str | None = None
    quantization: str | None = None
    n_ctx: int | None = Field(default=None, ge=256)
    n_gpu_layers: int = Field(default=-1, ge=-1)
    n_threads: int | None = Field(default=None, ge=1)
    n_batch: int | None = Field(default=None, ge=1)
    flash_attn: bool | None = None
    require_gpu_offload: bool = True
    expected_llama_cpp_version: str | None = PINNED_LLAMA_CPP_VERSION
    response_format_mode: Literal["json_schema", "json_object", "none"] = "json_schema"
    verbose: bool = False

    @model_validator(mode="after")
    def _validate_runtime_config(self) -> RuntimeConfig:
        if self.model_sha256 is not None and _MODEL_SHA256_RE.fullmatch(self.model_sha256.strip()) is None:
            raise ValueError("model_sha256 must be a 64-character hex SHA-256 digest")
        if self.backend == "llama_cpp":
            if self.n_batch is None:
                self.n_batch = 512
            if self.flash_attn is None:
                self.flash_attn = True
        return self


def runtime_config_from_environment(
    environ: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    """Build ``RuntimeConfig`` from ``AUTHENTIQ_*`` environment variables.

    Missing backend keeps the library's mock development default (``n_batch=None``,
    ``flash_attn=None``). When ``backend='llama_cpp'``, ``RuntimeConfig`` defaults
    ``n_batch=512`` and ``flash_attn=True`` unless explicitly overridden.
    """
    values = os.environ if environ is None else environ
    backend = values.get("AUTHENTIQ_RUNTIME_BACKEND")
    model_path = values.get("AUTHENTIQ_MODEL_PATH")
    if backend is not None and backend not in {"mock", "llama_cpp"}:
        raise ValueError("AUTHENTIQ_RUNTIME_BACKEND must be 'mock' or 'llama_cpp'")

    def parse_int(name: str, *, minimum: int | None = None) -> int | None:
        raw = values.get(name)
        if raw is None:
            return None
        try:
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


class LLMRuntime(ABC):
    """Abstract runtime interface separating gateway logic from inference engines."""

    @property
    @abstractmethod
    def runtime_id(self) -> str:
        """Stable identifier of the runtime backend/configuration."""

    @property
    def requires_exclusive_context(self) -> bool:
        """Whether native/stateful runtime calls must be strictly serialized."""
        return True

    @property
    def n_ctx(self) -> int | None:
        """Configured context-window token limit, or ``None`` when unenforced."""
        return None

    def count_tokens(self, prompt: BuiltPrompt) -> int | None:
        """Return exact prompt token count from the runtime tokenizer, or ``None``."""
        _ = prompt
        return None

    def check_context_budget(
        self, prompt: BuiltPrompt, config: GenerationConfig
    ) -> int | None:
        """Validate ``prompt_tokens + max_tokens <= n_ctx`` when ``n_ctx`` is set."""
        limit = self.n_ctx
        if limit is None:
            return None
        try:
            prompt_tokens = self.count_tokens(prompt)
        except ContextOverflowError:
            raise
        except TokenizerError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize runtime tokenizer failures
            raise TokenizerError(f"Tokenizer failure during context preflight: {exc}") from exc
        if prompt_tokens is None or isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
            raise TokenizerError(
                f"Runtime {self.runtime_id!r} enforces n_ctx={limit} but returned invalid token count: {prompt_tokens!r}"
            )
        if prompt_tokens < 0:
            raise TokenizerError(
                f"Tokenizer returned negative token count: {prompt_tokens}"
            )
        if prompt_tokens + config.max_tokens > limit:
            raise ContextOverflowError(
                prompt_tokens=prompt_tokens,
                max_tokens=config.max_tokens,
                n_ctx=limit,
            )
        return prompt_tokens

    def cancel_active_generation(self) -> None:
        """Optional hook notifying the runtime that an active generation was cancelled."""
        return None

    def reset_after_timeout(self) -> None:
        """Hook called after a timed-out call finally exits before reusing the context."""
        return None

    @abstractmethod
    def initialize(self) -> None:
        """Initialize runtime resources (called under stdout isolation)."""

    @abstractmethod
    def restart(self) -> None:
        """Tear down and reinitialize runtime resources after a crash."""

    @abstractmethod
    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        """Run single-sequence greedy generation for *prompt*."""

    def generate_cancellable(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
        cancel_token: CancellationToken | None = None,
    ) -> RawGeneration:
        """Cooperative-cancellation entry point defaulting to ``generate()``."""
        _ = cancel_token
        return self.generate(prompt, config)

    @abstractmethod
    def close(self) -> None:
        """Release runtime resources cleanly."""


class RuntimeLifecycleCoordinator:
    """Thread-safe lifecycle and exclusive-context coordinator for an ``LLMRuntime``."""

    def __init__(self, runtime: LLMRuntime) -> None:
        self._runtime = runtime
        self._cond = threading.Condition()
        self._state: RuntimeLifecycleState = "uninitialized"
        self._active_workers = 0
        self._preflight_active = False
        self._active_tokens: set[CancellationToken] = set()

    @property
    def state(self) -> RuntimeLifecycleState:
        """Return the current lifecycle state of the coordinated runtime."""
        with self._cond:
            return self._state

    @property
    def active_workers(self) -> int:
        """Return the number of active worker threads inside the runtime."""
        with self._cond:
            return self._active_workers

    def _cancel_all_active(self) -> None:
        for tok in list(self._active_tokens):
            tok.cancel()
        try:
            self._runtime.cancel_active_generation()
        except Exception:  # noqa: BLE001 - best-effort cancellation hook
            get_gateway_logger().warning(
                "Runtime cancel_active_generation() raised an exception", exc_info=True
            )

    def ensure_initialized(self, *, wait_timeout_seconds: float = 5.0) -> None:
        """Initialize the coordinated runtime at most once across callers."""
        deadline = time.monotonic() + max(0.0, wait_timeout_seconds)
        with self._cond:
            while self._state in ("initializing", "restarting"):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise RuntimeBusyError(
                        f"Timed out waiting for runtime state transition ({self._state})"
                    )
                self._cond.wait(timeout=rem)

            if self._state in ("ready", "generating", "cancelling", "busy_timed_out"):
                return
            if self._state in ("closed", "closing", "unavailable"):
                raise RuntimeUnavailableError(
                    f"Runtime {self._runtime.runtime_id!r} cannot initialize in state={self._state}"
                )
            self._state = "initializing"
            self._cond.notify_all()

        try:
            with redirect_stdout_to_stderr():
                self._runtime.initialize()
        except RuntimeCrashError:
            with self._cond:
                self._state = "uninitialized"
                self._cond.notify_all()
            raise
        except Exception:
            with self._cond:
                self._state = "unavailable"
                self._cond.notify_all()
            raise

        with self._cond:
            self._state = "ready"
            self._cond.notify_all()

    def preflight_context(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
    ) -> int | None:
        """Serialize context-budget tokenization against active exclusive execution."""
        if self._runtime.n_ctx is None:
            return None
        exclusive = self._runtime.requires_exclusive_context
        deadline = time.monotonic() + config.timeout_seconds
        with self._cond:
            while self._state in ("initializing", "restarting") or (
                exclusive
                and (
                    self._state in ("generating", "cancelling", "busy_timed_out")
                    or self._preflight_active
                    or self._active_workers > 0
                )
            ):
                if self._state in ("closed", "closing", "unavailable"):
                    raise RuntimeUnavailableError(
                        f"Runtime {self._runtime.runtime_id!r} is unavailable (state={self._state})"
                    )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if self._state == "busy_timed_out":
                        raise RuntimeBusyError(
                            "Runtime context is still processing a timed-out request"
                        )
                    raise RuntimeBusyError(
                        "Timed out waiting for exclusive runtime context before preflight"
                    )
                self._cond.wait(timeout=rem)

            if self._state == "busy_timed_out":
                raise RuntimeBusyError(
                    "Runtime context is still processing a timed-out request"
                )
            if self._state in ("closed", "closing", "unavailable"):
                raise RuntimeUnavailableError(
                    f"Runtime {self._runtime.runtime_id!r} is unavailable (state={self._state})"
                )
            if self._state == "uninitialized":
                raise RuntimeUnavailableError("Runtime is not initialized")
            self._preflight_active = True

        try:
            with redirect_stdout_to_stderr():
                return self._runtime.check_context_budget(prompt, config)
        finally:
            with self._cond:
                self._preflight_active = False
                self._cond.notify_all()

    def run_generation(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
        *,
        cancel_grace_seconds: float = 0.02,
        on_timeout_hung: Callable[[], None] | None = None,
        on_hung_finished: Callable[[], None] | None = None,
    ) -> RawGeneration:
        """Run single-generation call with serialization, timeout, and cancellation safety."""
        exclusive = self._runtime.requires_exclusive_context
        deadline = time.monotonic() + config.timeout_seconds
        token = CancellationToken()

        with self._cond:
            while self._state in ("initializing", "restarting") or (
                exclusive
                and (
                    self._state in ("generating", "cancelling", "busy_timed_out")
                    or self._preflight_active
                    or self._active_workers > 0
                )
            ):
                if self._state in ("closed", "closing", "unavailable"):
                    raise RuntimeUnavailableError(
                        f"Runtime {self._runtime.runtime_id!r} is unavailable (state={self._state})"
                    )
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if self._state == "busy_timed_out":
                        raise RuntimeBusyError(
                            "Runtime context is still processing a timed-out request"
                        )
                    raise RuntimeBusyError(
                        "Timed out waiting for exclusive runtime context"
                    )
                self._cond.wait(timeout=rem)

            if self._state == "busy_timed_out":
                raise RuntimeBusyError(
                    "Runtime context is still processing a timed-out request"
                )
            if self._state in ("closed", "closing", "unavailable"):
                raise RuntimeUnavailableError(
                    f"Runtime {self._runtime.runtime_id!r} is unavailable (state={self._state})"
                )
            if self._state != "ready":
                raise RuntimeBusyError(
                    f"Runtime context not ready (state={self._state})"
                )

            self._active_workers += 1
            self._active_tokens.add(token)
            if exclusive:
                self._state = "generating"
            self._cond.notify_all()

        result_box: dict[str, object] = {}
        worker_state = {"timed_out": False, "finished": False, "hung_recorded": False}
        done_event = threading.Event()

        def _worker() -> None:
            exc_caught: BaseException | None = None
            try:
                with redirect_stdout_to_stderr():
                    result_box["raw"] = self._runtime.generate_cancellable(
                        prompt, config, cancel_token=token
                    )
            except BaseException as exc:  # noqa: BLE001 - captured across daemon worker boundary
                exc_caught = exc
                result_box["exc"] = exc
            finally:
                hung_was_recorded = False
                with self._cond:
                    worker_state["finished"] = True
                    hung_was_recorded = worker_state["hung_recorded"]
                    self._active_workers = max(0, self._active_workers - 1)
                    self._active_tokens.discard(token)
                    if exclusive:
                        if self._state in ("generating", "cancelling"):
                            self._state = "ready"
                        elif self._state == "busy_timed_out":
                            if exc_caught is not None and not token.is_cancelled:
                                self._state = "unavailable"
                            else:
                                try:
                                    self._runtime.reset_after_timeout()
                                except Exception:  # noqa: BLE001
                                    self._state = "unavailable"
                                else:
                                    self._state = "ready"
                    done_event.set()
                    self._cond.notify_all()
                if hung_was_recorded and on_hung_finished is not None:
                    on_hung_finished()

        thread = threading.Thread(
            target=_worker,
            name=f"llm-gw-{prompt.task_id}",
            daemon=True,
        )
        thread.start()

        wait_budget = max(0.001, deadline - time.monotonic())
        finished = done_event.wait(timeout=wait_budget)
        if not finished:
            token.cancel()
            with self._cond:
                if not worker_state["finished"]:
                    if exclusive and self._state == "generating":
                        self._state = "cancelling"
                        self._cond.notify_all()
                    try:
                        self._runtime.cancel_active_generation()
                    except Exception:  # noqa: BLE001
                        get_gateway_logger().warning(
                            "Runtime cancel_active_generation() raised an exception",
                            exc_info=True,
                        )
                    if cancel_grace_seconds > 0.0 and not worker_state["finished"]:
                        self._cond.wait_for(
                            lambda: worker_state["finished"],
                            timeout=cancel_grace_seconds,
                        )
                    if not worker_state["finished"]:
                        worker_state["timed_out"] = True
                        worker_state["hung_recorded"] = True
                        if on_timeout_hung is not None:
                            on_timeout_hung()
                        if exclusive and self._state in ("generating", "cancelling"):
                            self._state = "busy_timed_out"
                            self._cond.notify_all()
            raise RuntimeTimeoutError(
                f"Gateway call for {prompt.task_id} timed out after "
                f"{config.timeout_seconds:.2f}s"
            )

        if "exc" in result_box:
            exc = result_box["exc"]
            if isinstance(exc, (RuntimeCrashError, RuntimeTimeoutError)):
                raise exc
            raise RuntimeCrashError(f"Runtime generation failed: {exc}") from exc
        raw = result_box.get("raw")
        if not isinstance(raw, RawGeneration):
            raise TypeError(
                f"Runtime returned unexpected payload type: {type(raw).__name__}"
            )
        return raw

    def restart(self, *, wait_timeout_seconds: float = 0.5) -> None:
        """Safely restart the runtime without racing with active workers."""
        deadline = time.monotonic() + max(0.0, wait_timeout_seconds)
        with self._cond:
            while self._state in ("initializing", "restarting"):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise RuntimeUnavailableError(
                        f"Timed out waiting to restart runtime (state={self._state})"
                    )
                self._cond.wait(timeout=rem)
            if self._state in ("closing", "closed"):
                raise RuntimeUnavailableError(
                    f"Cannot restart runtime in state={self._state}"
                )
            if self._active_workers > 0 or self._preflight_active or self._state in (
                "generating",
                "cancelling",
                "busy_timed_out",
            ):
                self._state = "restarting"
                self._cancel_all_active()
                self._cond.notify_all()
                while self._active_workers > 0 or self._preflight_active:
                    if self._state in ("closing", "closed"):
                        raise RuntimeUnavailableError(
                            f"Cannot restart runtime in state={self._state}"
                        )
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        self._state = "unavailable"
                        self._cond.notify_all()
                        raise RuntimeUnavailableError(
                            "Cannot restart runtime while active/timed-out generation is still running"
                        )
                    self._cond.wait(timeout=rem)
            if self._state in ("closing", "closed"):
                raise RuntimeUnavailableError(
                    f"Cannot restart runtime in state={self._state}"
                )
            self._state = "restarting"
            self._cond.notify_all()

        try:
            with redirect_stdout_to_stderr():
                self._runtime.restart()
        except Exception:
            with self._cond:
                self._state = "unavailable"
                self._cond.notify_all()
            raise

        with self._cond:
            self._state = "ready"
            self._cond.notify_all()

    def close(self, *, wait_timeout_seconds: float = 0.5) -> RuntimeLifecycleState:
        """Wait safely for active work or transition to ``unavailable`` instead of racing."""
        deadline = time.monotonic() + max(0.0, wait_timeout_seconds)
        with self._cond:
            if self._state == "closed":
                return "closed"
            if self._state == "unavailable" and self._active_workers == 0 and not self._preflight_active:
                return "unavailable"

            while self._state in ("initializing", "restarting"):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._state = "unavailable"
                    self._cond.notify_all()
                    return "unavailable"
                self._cond.wait(timeout=rem)

            if self._active_workers > 0 or self._preflight_active:
                self._state = "closing"
                self._cancel_all_active()
                self._cond.notify_all()
                while self._active_workers > 0 or self._preflight_active:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        self._state = "unavailable"
                        self._cond.notify_all()
                        get_gateway_logger().warning(
                            "Runtime shutdown entered unavailable state because an active "
                            "worker did not exit within %.2fs",
                            wait_timeout_seconds,
                        )
                        return "unavailable"
                    self._cond.wait(timeout=rem)

            self._state = "closing"
            self._cond.notify_all()

        try:
            with redirect_stdout_to_stderr():
                self._runtime.close()
        except Exception:
            with self._cond:
                self._state = "unavailable"
                self._cond.notify_all()
            raise

        with self._cond:
            self._state = "closed"
            self._cond.notify_all()
            return "closed"


_LIFECYCLE_LOCK = threading.Lock()
_LIFECYCLE_BY_RUNTIME: weakref.WeakKeyDictionary[LLMRuntime, RuntimeLifecycleCoordinator] = (
    weakref.WeakKeyDictionary()
)


def get_runtime_lifecycle(runtime: LLMRuntime) -> RuntimeLifecycleCoordinator:
    """Return the shared thread-safe ``RuntimeLifecycleCoordinator`` for *runtime*."""
    with _LIFECYCLE_LOCK:
        coord = _LIFECYCLE_BY_RUNTIME.get(runtime)
        if coord is None:
            coord = RuntimeLifecycleCoordinator(runtime)
            _LIFECYCLE_BY_RUNTIME[runtime] = coord
        return coord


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
        *,
        exclusive_context: bool = False,
    ) -> None:
        self._responder = responder
        self._exclusive_context = bool(exclusive_context)
        self._initialized = False
        self.init_count = 0
        self.restart_count = 0
        self.generate_count = 0
        self.close_count = 0

    @property
    def runtime_id(self) -> str:
        return "mock-deterministic-v1"

    @property
    def requires_exclusive_context(self) -> bool:
        return self._exclusive_context

    def initialize(self) -> None:
        self._initialized = True
        self.init_count += 1

    def restart(self) -> None:
        self._initialized = False
        self.restart_count += 1
        self.initialize()

    def close(self) -> None:
        self._initialized = False
        self.close_count += 1

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        if not self._initialized:
            self.initialize()
        self.generate_count += 1
        if self._responder is not None:
            raw = self._responder(prompt, config)
            return raw.model_copy(update={"evaluation_provenance": "mock_derived"})

        blocks = _parse_prompt_blocks(prompt.user_content)
        payload = self._build_deterministic_payload(prompt.task_id, blocks)
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        token_est = min(config.max_tokens, max(1, len(text) // 4))
        return RawGeneration(
            text=text,
            finish_reason="stop",
            tokens_generated=token_est,
            evaluation_provenance="mock_derived",
        )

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
                            "required": True,
                            "category": "control_flow",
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
            asked_text = _unescape_mock_preview(by_label.get("asked_text", "")).strip()
            answer = _unescape_mock_preview(by_label.get("candidate_answer", "")).strip()
            non_sub = classify_non_substantive_answer(answer, asked_text=asked_text)
            if non_sub is not None:
                status = "absent"
                specificity = "no_answer" if non_sub == "empty" else "generic"
            else:
                status = "covered"
                specificity = "specific_correct"
            return {
                "fact_results": [{"fact_id": fid, "status": status} for fid in fact_ids],
                "specificity": specificity,
                "manipulation_flags": [],
            }
        if task_id == "MT-09":
            answer = _unescape_mock_preview(by_label.get("candidate_answer", "")).strip()
            if classify_non_substantive_answer(answer) in ("empty", "placeholder"):
                return {"assertions": []}
            return {"assertions": [{"text": answer[:120], "kind": "behavior"}]}
        if task_id == "MT-10":
            unresolved_ids: list[str] = []
            meta = _unescape_mock_preview(by_label.get("target_metadata", ""))
            for token in meta.split():
                if token.startswith("unresolved="):
                    unresolved_ids = [x for x in token.split("=", 1)[1].split(",") if x]
            target_id = unresolved_ids[0] if unresolved_ids else "fact_1"
            return {
                "followup_question": "Could you explain the specific implementation details for that step?",
                "target_expected_fact_ids": [target_id],
                "rationale": "Mock runtime follow-up for unresolved expected fact.",
            }
        if task_id == "EV-01":
            excerpt_ids = [
                lbl.split(":", 1)[1]
                for lbl, _ in blocks
                if lbl.startswith("excerpt[") and ":" in lbl
            ]
            if not excerpt_ids:
                return {
                    "status": "insufficient_evidence",
                    "supporting_excerpt_ids": [],
                    "contradicting_excerpt_ids": [],
                    "supporting_span": None,
                    "explanation": "No repository excerpts supplied.",
                }
            return {
                "status": "supported",
                "supporting_excerpt_ids": [excerpt_ids[0]],
                "contradicting_excerpt_ids": [],
                "supporting_span": "excerpt[0]",
                "explanation": "Mock runtime grounded fact against supplied excerpt.",
            }
        raise KeyError(f"Unsupported mock task ID: {task_id!r}")


def _default_llama_cpp_loader() -> Any:
    """Import ``llama_cpp`` lazily so mock/CPU workflows never require CUDA wheels."""
    import llama_cpp  # type: ignore[import-not-found]

    return llama_cpp


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def probe_llama_cpp_environment(
    llama_module: Any | None = None,
    *,
    expected_version: str | None = PINNED_LLAMA_CPP_VERSION,
) -> dict[str, Any]:
    """Inspect ``llama-cpp-python`` availability, pinned version, and CUDA offload support."""
    mod = llama_module
    if mod is None:
        try:
            with redirect_stdout_to_stderr():
                mod = _default_llama_cpp_loader()
        except Exception as exc:  # noqa: BLE001 - clean offline probe boundary
            return {
                "installed": False,
                "version": None,
                "pinned_version_expected": expected_version,
                "version_matches_pinned": False if expected_version else None,
                "supports_gpu_offload": None,
                "system_info": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    version = getattr(mod, "__version__", None)
    supports_gpu: bool | None = None
    sys_info_str: str | None = None
    probe_error: str | None = None
    try:
        with redirect_stdout_to_stderr():
            gpu_fn = getattr(mod, "llama_supports_gpu_offload", None)
            if callable(gpu_fn):
                supports_gpu = bool(gpu_fn())
            sys_fn = getattr(mod, "llama_print_system_info", None)
            if callable(sys_fn):
                raw_info = sys_fn()
                if isinstance(raw_info, bytes):
                    sys_info_str = raw_info.decode("utf-8", "replace").strip()
                elif isinstance(raw_info, str):
                    sys_info_str = raw_info.strip()
    except Exception as exc:  # noqa: BLE001
        probe_error = f"{type(exc).__name__}: {exc}"

    version_ok = (version == expected_version) if expected_version is not None else None
    return {
        "installed": True,
        "version": version,
        "pinned_version_expected": expected_version,
        "version_matches_pinned": version_ok,
        "supports_gpu_offload": supports_gpu,
        "system_info": sys_info_str,
        "error": probe_error,
    }


class LlamaCppRuntime(LLMRuntime):
    """Offline in-process ``llama-cpp-python`` runtime adapter (ready for T4 E-01..E-05).

    Enforces local GGUF loading (zero network access), optional SHA-256 verification,
    CUDA GPU offload capability checks, exclusive context serialization, greedy
    single-sequence generation, and strict stdout-to-stderr isolation.
    """

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        llama_module_loader: Callable[[], Any] | None = None,
    ) -> None:
        if config.backend != "llama_cpp":
            raise ValueError(f"LlamaCppRuntime requires backend='llama_cpp', got {config.backend!r}")
        self._config = config
        self._loader = llama_module_loader or _default_llama_cpp_loader
        self._llama: Any | None = None
        self._llama_module: Any | None = None
        self._effective_n_ctx: int | None = config.n_ctx
        self._model_sha256_actual: str | None = None
        self._grammar_cache: dict[str, Any] = {}
        self._grammar_cache_lock = threading.Lock()
        self._grammar_cache_hits = 0
        self._grammar_cache_misses = 0

    @property
    def grammar_cache_hits(self) -> int:
        """Return total number of compiled grammar cache hits."""
        with self._grammar_cache_lock:
            return self._grammar_cache_hits

    @property
    def grammar_cache_misses(self) -> int:
        """Return total number of compiled grammar cache misses."""
        with self._grammar_cache_lock:
            return self._grammar_cache_misses

    @property
    def runtime_id(self) -> str:
        model_label = Path(self._config.model_path).name if self._config.model_path else "unconfigured"
        quant_label = self._config.quantization or "unspecified"
        return (
            f"llama_cpp:{model_label}:quant={quant_label}:"
            f"ctx={self._config.n_ctx}:gpu={self._config.n_gpu_layers}:fmt={self._config.response_format_mode}"
        )

    @property
    def requires_exclusive_context(self) -> bool:
        return True

    @property
    def n_ctx(self) -> int | None:
        return self._effective_n_ctx

    @property
    def model_sha256(self) -> str | None:
        """Return verified local GGUF SHA-256 digest once initialized, if computed."""
        return self._model_sha256_actual

    def initialize(self) -> None:
        with redirect_stdout_to_stderr():
            if self._llama is not None:
                return
            raw_path = self._config.model_path
            if not raw_path or not raw_path.strip():
                raise RuntimeUnavailableError("LlamaCppRuntime requires a non-empty local GGUF model_path")
            if _REMOTE_MODEL_URI_RE.match(raw_path.strip()):
                raise RuntimeUnavailableError(
                    f"Offline policy forbids remote model URI {raw_path!r}; supply a local GGUF path"
                )
            model_file = Path(raw_path)
            if not model_file.is_file():
                raise RuntimeUnavailableError(f"Local GGUF model file not found: {model_file}")

            expected_sha = self._config.model_sha256.strip().lower() if self._config.model_sha256 else None
            if expected_sha is not None:
                actual_sha = _compute_file_sha256(model_file)
                if actual_sha != expected_sha:
                    raise RuntimeUnavailableError(
                        f"GGUF SHA-256 mismatch for {model_file.name}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
                self._model_sha256_actual = actual_sha

            try:
                llama_mod = self._loader()
            except Exception as exc:  # noqa: BLE001 - missing/broken wheel or CUDA lib
                raise RuntimeUnavailableError(
                    f"llama-cpp-python failed to import: {type(exc).__name__}: {exc}"
                ) from exc

            expected_ver = self._config.expected_llama_cpp_version
            actual_ver = getattr(llama_mod, "__version__", None)
            if expected_ver is not None and actual_ver != expected_ver:
                raise RuntimeUnavailableError(
                    f"llama-cpp-python version mismatch: expected {expected_ver!r}, got {actual_ver!r}"
                )

            if self._config.require_gpu_offload and self._config.n_gpu_layers != 0:
                gpu_fn = getattr(llama_mod, "llama_supports_gpu_offload", None)
                if not callable(gpu_fn) or not bool(gpu_fn()):
                    raise RuntimeUnavailableError(
                        "CUDA GPU offloading is unavailable (llama_supports_gpu_offload() is False or missing)"
                    )

            if self._config.require_gpu_offload and self._config.n_gpu_layers == 0:
                raise RuntimeUnavailableError(
                    "GPU offload is required, but n_gpu_layers=0 disables all model-layer offload"
                )

            llama_cls = getattr(llama_mod, "Llama", None)
            if llama_cls is None:
                raise RuntimeUnavailableError("llama_cpp module does not expose Llama class")

            llama_kwargs: dict[str, Any] = {
                "model_path": str(model_file),
                "n_gpu_layers": self._config.n_gpu_layers,
                "seed": 0,
                "verbose": self._config.verbose,
            }
            if self._config.n_ctx is not None:
                llama_kwargs["n_ctx"] = self._config.n_ctx
            if self._config.n_threads is not None:
                llama_kwargs["n_threads"] = self._config.n_threads
            if self._config.n_batch is not None:
                llama_kwargs["n_batch"] = self._config.n_batch
            if self._config.flash_attn is not None:
                llama_kwargs["flash_attn"] = self._config.flash_attn

            try:
                instance = llama_cls(**llama_kwargs)
            except Exception as exc:  # noqa: BLE001 - corrupt GGUF / CUDA alloc failure
                raise RuntimeUnavailableError(
                    f"Failed to initialize LlamaCppRuntime from {model_file.name}: {exc}"
                ) from exc

            self._llama = instance
            self._llama_module = llama_mod
            if self._effective_n_ctx is None and callable(getattr(instance, "n_ctx", None)):
                try:
                    reported_ctx = int(instance.n_ctx())
                    if reported_ctx >= 256:
                        self._effective_n_ctx = reported_ctx
                except (TypeError, ValueError):
                    pass

    @staticmethod
    def _resolve_chat_formatter(llama_instance: Any) -> tuple[Callable[..., Any] | None, bool]:
        """Extract the registered chat formatter and whether a chat format is configured."""
        handler = getattr(llama_instance, "chat_handler", None)
        has_configured_format = handler is not None
        if handler is None:
            chat_format = getattr(llama_instance, "chat_format", None)
            chat_handlers = getattr(llama_instance, "_chat_handlers", None)
            if isinstance(chat_format, str) and chat_format and isinstance(chat_handlers, Mapping):
                has_configured_format = True
                handler = chat_handlers.get(chat_format)
        if handler is None:
            return None, has_configured_format
        direct = getattr(handler, "formatter", None)
        if callable(direct):
            return direct, True
        closure = getattr(handler, "__closure__", None) or ()
        for cell in closure:
            try:
                obj = cell.cell_contents
            except ValueError:
                continue
            if callable(obj) and (
                hasattr(obj, "to_chat_handler")
                or "ChatFormatter" in type(obj).__name__
            ):
                return obj, True
        return None, True

    def count_tokens(self, prompt: BuiltPrompt) -> int:
        with redirect_stdout_to_stderr():
            if self._llama is None:
                raise RuntimeUnavailableError("LlamaCppRuntime is not initialized")
            tokenize_fn = getattr(self._llama, "tokenize", None)
            if not callable(tokenize_fn):
                raise TokenizerError("Llama instance does not expose tokenize()")

            messages = [
                {"role": "system", "content": prompt.system_instruction},
                {"role": "user", "content": prompt.user_content},
            ]
            formatter, has_configured_format = self._resolve_chat_formatter(self._llama)
            add_bos = True
            if formatter is not None:
                try:
                    formatted = formatter(messages=messages)
                except Exception as exc:  # noqa: BLE001
                    raise TokenizerError(
                        f"Chat formatter failed during count_tokens: {exc}"
                    ) from exc
                formatted_prompt = getattr(formatted, "prompt", None)
                if not isinstance(formatted_prompt, str):
                    raise TokenizerError(
                        "Chat formatter returned invalid prompt payload during count_tokens"
                    )
                prompt_bytes = formatted_prompt.encode("utf-8")
                add_bos = not bool(getattr(formatted, "added_special", False))
            elif has_configured_format:
                raise TokenizerError(
                    "Could not resolve chat formatter for configured "
                    f"chat_format={getattr(self._llama, 'chat_format', None)!r}"
                )
            else:
                prompt_bytes = f"{prompt.system_instruction}\n\n{prompt.user_content}".encode(
                    "utf-8"
                )

            try:
                tokens = tokenize_fn(prompt_bytes, add_bos=add_bos, special=True)
            except TypeError:
                try:
                    tokens = tokenize_fn(prompt_bytes, add_bos=add_bos)
                except TypeError:
                    tokens = tokenize_fn(prompt_bytes)
            return len(tokens)

    def reset_after_timeout(self) -> None:
        with redirect_stdout_to_stderr():
            if self._llama is not None and callable(getattr(self._llama, "reset", None)):
                self._llama.reset()

    def restart(self) -> None:
        self.close()
        self.initialize()

    def close(self) -> None:
        with redirect_stdout_to_stderr():
            instance = self._llama
            self._llama = None
            self._llama_module = None
            with self._grammar_cache_lock:
                self._grammar_cache.clear()
            if instance is not None:
                close_fn = getattr(instance, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:  # noqa: BLE001 - cleanup must never fail silently as stdout
                        get_gateway_logger().warning(
                            "Exception while closing Llama instance", exc_info=True
                        )
                del instance
                gc.collect()

    @staticmethod
    def _normalize_finish_reason(raw_reason: object, has_text: bool) -> Literal["stop", "length", "error"]:
        if raw_reason == "length":
            return "length"
        if raw_reason == "error":
            return "error"
        if raw_reason in ("stop", "eos", None):
            return "stop" if has_text or raw_reason == "stop" else "error"
        return "stop" if has_text else "error"

    def _consume_completion(
        self,
        result: Any,
        cancel_token: CancellationToken | None,
        *,
        started_monotonic: float | None = None,
        grammar_cache_hit: bool | None = None,
    ) -> RawGeneration:
        t0 = started_monotonic if started_monotonic is not None else time.monotonic()
        if isinstance(result, Mapping):
            choices = result.get("choices") or ()
            first = choices[0] if choices else {}
            message = first.get("message") if isinstance(first, Mapping) else {}
            text = str((message or {}).get("content") or "")
            raw_finish = first.get("finish_reason") if isinstance(first, Mapping) else None
            usage = result.get("usage") if isinstance(result.get("usage"), Mapping) else {}
            tokens_gen = int(usage.get("completion_tokens") or 0)
            raw_prompt_toks = usage.get("prompt_tokens")
            prompt_toks = int(raw_prompt_toks) if isinstance(raw_prompt_toks, (int, float)) and raw_prompt_toks >= 0 else None
            finish_reason = self._normalize_finish_reason(raw_finish, bool(text.strip()))
            total_ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 2)
            return RawGeneration(
                text=text,
                finish_reason=finish_reason,
                tokens_generated=max(0, tokens_gen),
                evaluation_provenance="runtime_declared",
                prompt_tokens=prompt_toks,
                total_ms=total_ms,
                grammar_cache_hit=grammar_cache_hit,
            )

        text_chunks: list[str] = []
        raw_finish: object = None
        tokens_gen = 0
        prompt_toks: int | None = None
        first_token_t: float | None = None
        try:
            for chunk in result:
                if cancel_token is not None and cancel_token.is_cancelled:
                    raise RuntimeTimeoutError("Generation cancelled while streaming")
                if not isinstance(chunk, Mapping):
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, Mapping):
                    raw_pt = usage.get("prompt_tokens")
                    if isinstance(raw_pt, (int, float)) and raw_pt >= 0:
                        prompt_toks = int(raw_pt)
                choices = chunk.get("choices") or ()
                if not choices or not isinstance(choices[0], Mapping):
                    continue
                choice0 = choices[0]
                delta = choice0.get("delta")
                if isinstance(delta, Mapping):
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        if first_token_t is None:
                            first_token_t = time.monotonic()
                        text_chunks.append(piece)
                        tokens_gen += 1
                if choice0.get("finish_reason") is not None:
                    raw_finish = choice0.get("finish_reason")
        finally:
            close_iter = getattr(result, "close", None)
            if callable(close_iter):
                try:
                    close_iter()
                except Exception:  # noqa: BLE001
                    pass

        t_end = time.monotonic()
        total_ms = round(max(0.0, (t_end - t0) * 1000.0), 2)
        prefill_ms = (
            round(max(0.0, (first_token_t - t0) * 1000.0), 2)
            if first_token_t is not None
            else None
        )
        decode_ms = (
            round(max(0.0, (t_end - first_token_t) * 1000.0), 2)
            if first_token_t is not None
            else None
        )
        full_text = "".join(text_chunks)
        finish_reason = self._normalize_finish_reason(raw_finish, bool(full_text.strip()))
        return RawGeneration(
            text=full_text,
            finish_reason=finish_reason,
            tokens_generated=max(0, tokens_gen),
            evaluation_provenance="runtime_declared",
            prompt_tokens=prompt_toks,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_ms=total_ms,
            grammar_cache_hit=grammar_cache_hit,
        )

    def _get_or_compile_grammar(
        self, output_schema: Mapping[str, Any]
    ) -> tuple[Any | None, bool | None]:
        """Compile and cache a ``LlamaGrammar`` keyed by canonical schema SHA-256."""
        grammar_cls = getattr(self._llama_module, "LlamaGrammar", None)
        from_json_schema = getattr(grammar_cls, "from_json_schema", None) if grammar_cls is not None else None
        if not callable(from_json_schema):
            return None, None

        schema_json = canonical_json(dict(output_schema))
        schema_hash = hashlib.sha256(schema_json.encode("utf-8")).hexdigest()
        with self._grammar_cache_lock:
            if schema_hash in self._grammar_cache:
                self._grammar_cache_hits += 1
                grammar = self._grammar_cache[schema_hash]
                reset_fn = getattr(grammar, "reset", None)
                if callable(reset_fn):
                    reset_fn()
                return grammar, True
            try:
                try:
                    grammar = from_json_schema(schema_json, verbose=self._config.verbose)
                except TypeError:
                    grammar = from_json_schema(schema_json)
            except Exception as exc:  # noqa: BLE001 - fall back to response_format cleanly
                get_gateway_logger().warning(
                    "LlamaGrammar compilation failed; falling back to response_format: %s",
                    type(exc).__name__,
                )
                return None, None
            self._grammar_cache[schema_hash] = grammar
            self._grammar_cache_misses += 1
            return grammar, False

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        return self.generate_cancellable(prompt, config, cancel_token=None)

    def generate_cancellable(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
        cancel_token: CancellationToken | None = None,
    ) -> RawGeneration:
        with redirect_stdout_to_stderr():
            if cancel_token is not None and cancel_token.is_cancelled:
                raise RuntimeTimeoutError("Generation cancelled before inference started")
            if self._llama is None:
                self.initialize()
            assert self._llama is not None

            call_kwargs: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": prompt.system_instruction},
                    {"role": "user", "content": prompt.user_content},
                ],
                "temperature": config.temperature,
                "top_k": config.top_k,
                "seed": config.seed,
                "max_tokens": config.max_tokens,
                "stream": cancel_token is not None,
            }
            grammar_cache_hit: bool | None = None
            if self._config.response_format_mode == "json_schema":
                compiled_grammar, grammar_cache_hit = self._get_or_compile_grammar(
                    prompt.output_schema
                )
                if compiled_grammar is not None:
                    call_kwargs["grammar"] = compiled_grammar
                else:
                    call_kwargs["response_format"] = {
                        "type": "json_object",
                        "schema": prompt.output_schema,
                    }
            elif self._config.response_format_mode == "json_object":
                call_kwargs["response_format"] = {"type": "json_object"}

            try:
                started_t = time.monotonic()
                reset_fn = getattr(self._llama, "reset", None)
                if callable(reset_fn):
                    reset_fn()
                raw_result = self._llama.create_chat_completion(**call_kwargs)
                return self._consume_completion(
                    raw_result,
                    cancel_token,
                    started_monotonic=started_t,
                    grammar_cache_hit=grammar_cache_hit,
                )
            except (RuntimeTimeoutError, RuntimeUnavailableError, RuntimeCrashError):
                raise
            except Exception as exc:  # noqa: BLE001 - wrap native completion crash cleanly
                raise RuntimeCrashError(f"LlamaCppRuntime generation failed: {exc}") from exc


def create_runtime(config: RuntimeConfig | None = None) -> LLMRuntime:
    """Create an ``LLMRuntime`` from *config*, keeping ``pending_local`` explicitly gated."""
    cfg = config or RuntimeConfig()
    if cfg.backend == "mock":
        return MockLLMRuntime()
    if cfg.backend == "llama_cpp":
        return LlamaCppRuntime(cfg)
    raise RuntimeUnavailableError(
        "Real local runtime loader is pending T4 experiments E-01..E-05 and "
        "approval of D-M1..D-M7."
    )


__all__ = [
    "PINNED_LLAMA_CPP_CORE_COMMIT",
    "PINNED_LLAMA_CPP_VERSION",
    "PINNED_LLAMA_CPP_WRAPPER_COMMIT",
    "CancellationToken",
    "ContextOverflowError",
    "GenerationConfig",
    "LLMRuntime",
    "LlamaCppRuntime",
    "MockLLMRuntime",
    "RawGeneration",
    "RuntimeBusyError",
    "RuntimeConfig",
    "RuntimeCrashError",
    "RuntimeLifecycleCoordinator",
    "RuntimeLifecycleState",
    "RuntimeTimeoutError",
    "RuntimeUnavailableError",
    "TokenizerError",
    "create_runtime",
    "get_gateway_logger",
    "get_runtime_lifecycle",
    "probe_llama_cpp_environment",
    "redirect_stdout_to_stderr",
    "runtime_config_from_environment",
]
