"""Central LLM Gateway: prompt construction, caching, validation, retry, and fallback."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping
from typing import Any

from pydantic import Field, ValidationError

from ai_interviewer.llm_gateway.prompts import BuiltPrompt, build_prompt
from ai_interviewer.llm_gateway.runtime import (
    GenerationConfig,
    LLMRuntime,
    MockLLMRuntime,
    RawGeneration,
    RuntimeCrashError,
    RuntimeTimeoutError,
    get_gateway_logger,
    redirect_stdout_to_stderr,
)
from ai_interviewer.llm_gateway.tasks import (
    ModelTaskSpec,
    TaskId,
    TaskInput,
    TaskOutput,
    get_task,
)
from ai_interviewer.models import NonEmptyText, _StrictModel
from ai_interviewer.utils.hashing import canonical_json

_MAX_CRASH_RETRIES = 1
_MAX_HUNG_WORKERS = 2


class _OutputValidationError(ValueError):
    """Internal marker for truncated, malformed, or schema-invalid model output."""


def _reject_non_finite_constant(token: str) -> Any:
    raise _OutputValidationError(f"Non-finite JSON constant rejected: {token!r}")


class GatewayResponse(_StrictModel):
    """Typed envelope returned by ``LLMGateway.invoke()``."""

    task_id: TaskId
    output: TaskOutput
    fallback_used: bool
    cached: bool = False
    attempts: int = Field(ge=0)
    prompt_hash: NonEmptyText
    error_reason: str | None = None


class LLMGateway:
    """Sole gateway for bounded local model inference (D-002, L2/L6)."""

    def __init__(
        self,
        runtime: LLMRuntime | None = None,
        default_timeout_seconds: float = 9.0,
    ) -> None:
        if not (0.0 < default_timeout_seconds < 10.0):
            raise ValueError(
                "default_timeout_seconds must satisfy 0 < timeout < 10.0"
            )
        self._runtime: LLMRuntime = runtime if runtime is not None else MockLLMRuntime()
        self._default_timeout_seconds = default_timeout_seconds
        self._cache: dict[str, GatewayResponse] = {}
        self._initialized = False
        self._hung_lock = threading.Lock()
        self._hung_workers = 0
        self._logger = get_gateway_logger()

    @property
    def runtime(self) -> LLMRuntime:
        """Return the underlying runtime instance."""
        return self._runtime

    @property
    def cache_size(self) -> int:
        """Return the number of valid cached responses currently stored."""
        return len(self._cache)

    def clear_cache(self) -> None:
        """Clear the in-process prompt-hash cache."""
        self._cache.clear()

    def close(self) -> None:
        """Close underlying runtime resources under stdout isolation."""
        with redirect_stdout_to_stderr():
            self._runtime.close()
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            with redirect_stdout_to_stderr():
                self._runtime.initialize()
            self._initialized = True

    def _build_generation_config(
        self,
        task_spec: ModelTaskSpec,
        timeout_seconds: float | None,
    ) -> GenerationConfig:
        effective_timeout = (
            self._default_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        return GenerationConfig(
            temperature=0.0,
            top_k=1,
            n_sequences=1,
            seed=0,
            max_tokens=task_spec.max_tokens,
            timeout_seconds=effective_timeout,
        )

    def _compute_cache_key(
        self,
        task_spec: ModelTaskSpec,
        prompt: BuiltPrompt,
        config: GenerationConfig,
    ) -> str:
        payload = {
            "task_id": task_spec.task_id,
            "prompt_hash": prompt.prompt_hash,
            "generation_config": config.model_dump(mode="python"),
            "runtime_id": self._runtime.runtime_id,
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    @property
    def active_hung_workers(self) -> int:
        """Return count of timed-out daemon worker threads still executing."""
        with self._hung_lock:
            return self._hung_workers

    def _generate_with_timeout(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
    ) -> RawGeneration:
        """Run runtime generation in a daemon thread with bounded hung-thread protection."""
        with self._hung_lock:
            if self._hung_workers >= _MAX_HUNG_WORKERS:
                raise RuntimeTimeoutError(
                    f"Gateway skipped {prompt.task_id}: {self._hung_workers} timed-out "
                    "worker thread(s) still running"
                )

        result_box: dict[str, Any] = {}
        state = {"timed_out": False, "finished": False}

        def _worker() -> None:
            try:
                with redirect_stdout_to_stderr():
                    result_box["raw"] = self._runtime.generate(prompt, config)
            except BaseException as exc:  # noqa: BLE001 - captured across worker thread
                result_box["exc"] = exc
            finally:
                with self._hung_lock:
                    state["finished"] = True
                    if state["timed_out"]:
                        self._hung_workers = max(0, self._hung_workers - 1)

        thread = threading.Thread(
            target=_worker,
            name=f"llm-gw-{prompt.task_id}",
            daemon=True,
        )
        thread.start()
        thread.join(timeout=config.timeout_seconds)
        if thread.is_alive():
            with self._hung_lock:
                if not state["finished"]:
                    state["timed_out"] = True
                    self._hung_workers += 1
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
            raise _OutputValidationError(
                f"Runtime returned unexpected payload type: {type(raw).__name__}"
            )
        return raw

    @staticmethod
    def _parse_and_validate_output(
        task_spec: ModelTaskSpec,
        raw: RawGeneration,
    ) -> TaskOutput:
        if raw.finish_reason == "length":
            raise _OutputValidationError(
                f"Truncated model output for {task_spec.task_id}: finish_reason='length'"
            )
        if raw.finish_reason == "error":
            raise RuntimeCrashError(
                f"Runtime reported finish_reason='error' for {task_spec.task_id}"
            )
        stripped = raw.text.strip()
        if not stripped:
            raise _OutputValidationError(
                f"Empty/truncated model output for {task_spec.task_id}"
            )
        try:
            parsed = json.loads(stripped, parse_constant=_reject_non_finite_constant)
        except json.JSONDecodeError as exc:
            raise _OutputValidationError(
                f"Malformed or truncated JSON for {task_spec.task_id}: {exc.msg}"
            ) from exc

        if not isinstance(parsed, dict):
            raise _OutputValidationError(
                f"Expected JSON object for {task_spec.task_id}, got {type(parsed).__name__}"
            )

        try:
            return task_spec.output_model.model_validate(parsed)
        except ValidationError as exc:
            raise _OutputValidationError(
                f"Schema validation failed for {task_spec.task_id}: {exc.error_count()} error(s)"
            ) from exc

    def _run_fallback(
        self,
        task_spec: ModelTaskSpec,
        validated_input: TaskInput,
        attempts: int,
        cache_key: str,
        reason: str,
    ) -> GatewayResponse:
        raw_fallback = task_spec.fallback_fn(validated_input)
        validated_fallback = task_spec.output_model.model_validate(raw_fallback)
        return GatewayResponse(
            task_id=task_spec.task_id,
            output=validated_fallback,
            fallback_used=True,
            cached=False,
            attempts=attempts,
            prompt_hash=cache_key,
            error_reason=reason,
        )

    def invoke(
        self,
        task_id: str,
        payload: TaskInput | Mapping[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> GatewayResponse:
        """Execute registered task *task_id* with caching, validation, retry, and fallback."""
        task_spec = get_task(task_id)
        validated_input = task_spec.input_model.model_validate(payload)
        gen_config = self._build_generation_config(task_spec, timeout_seconds)
        prompt = build_prompt(task_spec, validated_input)
        cache_key = self._compute_cache_key(task_spec, prompt, gen_config)

        cached_response = self._cache.get(cache_key)
        if cached_response is not None:
            return cached_response.model_copy(update={"cached": True, "attempts": 0})

        attempts = 0
        for retry_idx in range(_MAX_CRASH_RETRIES + 1):
            attempts += 1
            try:
                self._ensure_initialized()
                raw = self._generate_with_timeout(prompt, gen_config)
                validated_output = self._parse_and_validate_output(task_spec, raw)
            except RuntimeCrashError as exc:
                self._logger.warning(
                    "Runtime crash on %s (attempt %d/%d): %s",
                    task_id,
                    attempts,
                    _MAX_CRASH_RETRIES + 1,
                    exc,
                )
                if retry_idx < _MAX_CRASH_RETRIES:
                    try:
                        with redirect_stdout_to_stderr():
                            self._runtime.restart()
                        self._initialized = True
                    except Exception as restart_exc:  # noqa: BLE001
                        self._initialized = False
                        self._logger.error(
                            "Runtime restart failed on %s: %s", task_id, restart_exc
                        )
                        return self._run_fallback(
                            task_spec,
                            validated_input,
                            attempts,
                            cache_key,
                            f"runtime_crash_restart_failed: {restart_exc}",
                        )
                    continue
                return self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"runtime_crash_exhausted: {exc}",
                )
            except RuntimeTimeoutError as exc:
                self._logger.warning("Gateway timeout on %s: %s", task_id, exc)
                return self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"timeout: {exc}",
                )
            except _OutputValidationError as exc:
                self._logger.warning("Output validation failed on %s: %s", task_id, exc)
                return self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"invalid_output: {exc}",
                )

            response = GatewayResponse(
                task_id=task_spec.task_id,
                output=validated_output,
                fallback_used=False,
                cached=False,
                attempts=attempts,
                prompt_hash=cache_key,
                error_reason=None,
            )
            self._cache[cache_key] = response
            return response

        # Defensive unreachable fallback guard
        return self._run_fallback(  # pragma: no cover
            task_spec,
            validated_input,
            attempts,
            cache_key,
            "runtime_crash_exhausted",
        )


__all__ = [
    "GatewayResponse",
    "LLMGateway",
]
