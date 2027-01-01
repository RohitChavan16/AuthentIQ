"""Central LLM Gateway: prompt construction, caching, validation, retry, and fallback."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter, deque
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, ValidationError

from ai_interviewer.llm_gateway.prompts import BuiltPrompt, build_prompt
from ai_interviewer.llm_gateway.runtime import (
    ContextOverflowError,
    GenerationConfig,
    LlamaCppRuntime,
    LLMRuntime,
    MockLLMRuntime,
    RawGeneration,
    RuntimeBusyError,
    RuntimeCrashError,
    RuntimeLifecycleCoordinator,
    RuntimeLifecycleState,
    RuntimeTimeoutError,
    RuntimeUnavailableError,
    TokenizerError,
    get_gateway_logger,
    get_runtime_lifecycle,
    redirect_stdout_to_stderr,
)
from ai_interviewer.llm_gateway.tasks import (
    FACT_GROUNDING_TASK_SPEC,
    FactGroundingInput,
    FactGroundingOutput,
    MT03Input,
    MT03Output,
    MT08Input,
    MT08Output,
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


def validate_output_against_input(
    task_spec: ModelTaskSpec,
    validated_input: TaskInput,
    validated_output: TaskOutput,
) -> None:
    """Enforce deterministic input/output identity contracts for MT-03 and MT-08."""
    if task_spec.task_id == "MT-03":
        assert isinstance(validated_input, MT03Input)
        assert isinstance(validated_output, MT03Output)
        supplied_ids = {item.excerpt_id for item in validated_input.excerpts}
        if not supplied_ids:
            if validated_output.label != "not_found" or validated_output.excerpt_id is not None:
                raise _OutputValidationError(
                    "MT-03 output invalid for empty excerpts: expected label='not_found' and excerpt_id=None"
                )
            return
        if validated_output.label in ("supports", "contradicts"):
            if validated_output.excerpt_id not in supplied_ids:
                raise _OutputValidationError(
                    f"MT-03 excerpt_id {validated_output.excerpt_id!r} not in supplied excerpts {sorted(supplied_ids)!r}"
                )
        elif validated_output.excerpt_id is not None:
            raise _OutputValidationError(
                f"MT-03 label='not_found' requires excerpt_id=None, got {validated_output.excerpt_id!r}"
            )
        return

    if task_spec.task_id == "MT-08":
        assert isinstance(validated_input, MT08Input)
        assert isinstance(validated_output, MT08Output)
        expected_counts = Counter(item.fact_id for item in validated_input.checklist)
        actual_counts = Counter(item.fact_id for item in validated_output.fact_results)
        if actual_counts == expected_counts:
            return
        missing = sorted((expected_counts - actual_counts).keys())
        extra = sorted((actual_counts - expected_counts).keys())
        duplicates = sorted(fid for fid, count in actual_counts.items() if count > 1)
        raise _OutputValidationError(
            "MT-08 checklist identity mismatch: "
            f"missing={missing}, extra={extra}, duplicates={duplicates}"
        )

    if task_spec.task_id == "EV-01":
        assert isinstance(validated_input, FactGroundingInput)
        assert isinstance(validated_output, FactGroundingOutput)
        supplied_ids = {item.excerpt_id for item in validated_input.excerpts}
        if not supplied_ids:
            if validated_output.status != "insufficient_evidence":
                raise _OutputValidationError(
                    "EV-01 output invalid for empty excerpts: expected status='insufficient_evidence'"
                )
            if validated_output.supporting_excerpt_ids or validated_output.contradicting_excerpt_ids:
                raise _OutputValidationError(
                    "EV-01 output invalid for empty excerpts: excerpt IDs must be empty"
                )
            return
        unknown_sup = [eid for eid in validated_output.supporting_excerpt_ids if eid not in supplied_ids]
        unknown_con = [eid for eid in validated_output.contradicting_excerpt_ids if eid not in supplied_ids]
        if unknown_sup or unknown_con:
            raise _OutputValidationError(
                f"EV-01 cited unknown excerpt_id(s): supporting={unknown_sup}, contradicting={unknown_con}"
            )
        return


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
    evaluation_provenance: Literal[
        "mock_derived", "runtime_declared", "unverified"
    ] = "unverified"


class TaskDiagnostic(_StrictModel):
    """Privacy-safe lifecycle facts for one gateway task invocation."""

    task_id: TaskId
    runtime_selected: str
    runtime_initialized: bool
    submitted_to_model: bool
    inference_completed: bool
    schema_validated: bool
    fallback_used: bool
    cached: bool = False
    prompt_tokens: int | None = Field(default=None, ge=0)
    tokens_generated: int | None = Field(default=None, ge=0)
    total_ms: float | None = Field(default=None, ge=0.0)
    prefill_ms: float | None = Field(default=None, ge=0.0)
    decode_ms: float | None = Field(default=None, ge=0.0)
    timed_out: bool = False
    runtime_busy: bool = False
    runtime_state: str | None = None
    grammar_cache_hit: bool | None = None


class LLMGateway:
    """Sole gateway for bounded local model inference (D-002, L2/L6)."""

    def __init__(
        self,
        runtime: LLMRuntime | None = None,
        default_timeout_seconds: float = 9.0,
        *,
        owns_runtime: bool | None = None,
        cancel_grace_seconds: float = 0.02,
        shutdown_wait_seconds: float = 0.5,
    ) -> None:
        if not (0.0 < default_timeout_seconds < 10.0):
            raise ValueError(
                "default_timeout_seconds must satisfy 0 < timeout < 10.0"
            )
        if cancel_grace_seconds < 0.0:
            raise ValueError("cancel_grace_seconds must be >= 0.0")
        if shutdown_wait_seconds < 0.0:
            raise ValueError("shutdown_wait_seconds must be >= 0.0")
        self._runtime: LLMRuntime = runtime if runtime is not None else MockLLMRuntime()
        self._owns_runtime = (runtime is None) if owns_runtime is None else bool(owns_runtime)
        self._lifecycle: RuntimeLifecycleCoordinator = get_runtime_lifecycle(self._runtime)
        self._default_timeout_seconds = default_timeout_seconds
        self._cancel_grace_seconds = float(cancel_grace_seconds)
        self._shutdown_wait_seconds = float(shutdown_wait_seconds)
        self._cache: dict[str, GatewayResponse] = {}
        self._initialized = False
        self._closed = False
        self._hung_lock = threading.Lock()
        self._hung_workers = 0
        self._logger = get_gateway_logger()
        self._diagnostics: deque[TaskDiagnostic] = deque(maxlen=256)

    @property
    def runtime(self) -> LLMRuntime:
        """Return the underlying runtime instance."""
        return self._runtime

    @property
    def owns_runtime(self) -> bool:
        """Whether ``close()`` is permitted to shut down the underlying runtime."""
        return self._owns_runtime

    @property
    def runtime_state(self) -> RuntimeLifecycleState:
        """Return the current lifecycle state of the coordinated runtime."""
        return self._lifecycle.state

    @property
    def runtime_identity(self) -> str:
        """Return the stable backend identifier without exposing model paths."""
        # Treat subclasses that inherit the deterministic mock evaluator as mock
        # too. A subclass with its own generation implementation remains custom.
        if (
            isinstance(self._runtime, MockLLMRuntime)
            and type(self._runtime).generate is MockLLMRuntime.generate
        ):
            return "mock"
        if type(self._runtime) is LlamaCppRuntime:
            return "llama_cpp"
        return "custom"

    def initialize(self) -> None:
        """Initialize the selected runtime now, raising if it is unavailable."""
        if self._closed:
            raise RuntimeUnavailableError("LLMGateway session is closed")
        self._lifecycle.ensure_initialized(wait_timeout_seconds=self._shutdown_wait_seconds)
        self._initialized = True

    @property
    def cache_size(self) -> int:
        """Return the number of valid cached responses currently stored."""
        return len(self._cache)

    @property
    def task_diagnostics(self) -> tuple[TaskDiagnostic, ...]:
        """Recent per-task execution states; contains no prompts or candidate data."""
        return tuple(self._diagnostics)

    def _record_diagnostic(
        self,
        task_id: TaskId,
        *,
        initialized: bool,
        submitted: bool,
        inferred: bool,
        validated: bool,
        fallback: bool,
        cached: bool = False,
        prompt_tokens: int | None = None,
        tokens_generated: int | None = None,
        total_ms: float | None = None,
        prefill_ms: float | None = None,
        decode_ms: float | None = None,
        timed_out: bool = False,
        runtime_busy: bool = False,
        runtime_state: str | None = None,
        grammar_cache_hit: bool | None = None,
    ) -> None:
        item = TaskDiagnostic(
            task_id=task_id,
            runtime_selected=self.runtime_identity,
            runtime_initialized=initialized,
            submitted_to_model=submitted,
            inference_completed=inferred,
            schema_validated=validated,
            fallback_used=fallback,
            cached=cached,
            prompt_tokens=prompt_tokens,
            tokens_generated=tokens_generated,
            total_ms=total_ms,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            timed_out=timed_out,
            runtime_busy=runtime_busy,
            runtime_state=runtime_state,
            grammar_cache_hit=grammar_cache_hit,
        )
        self._diagnostics.append(item)
        self._logger.info(
            "Task %s runtime=%s initialized=%s submitted=%s inferred=%s schema_valid=%s "
            "fallback=%s cached=%s prompt_tokens=%s tokens_generated=%s total_ms=%s "
            "prefill_ms=%s decode_ms=%s timed_out=%s runtime_busy=%s runtime_state=%s grammar_cache_hit=%s",
            task_id,
            item.runtime_selected,
            initialized,
            submitted,
            inferred,
            validated,
            fallback,
            cached,
            prompt_tokens,
            tokens_generated,
            total_ms,
            prefill_ms,
            decode_ms,
            timed_out,
            runtime_busy,
            runtime_state,
            grammar_cache_hit,
        )

    def clear_cache(self) -> None:
        """Clear the in-process prompt-hash cache."""
        self._cache.clear()

    def close(self, *, wait_timeout_seconds: float | None = None) -> RuntimeLifecycleState:
        """Close gateway state and owned runtime cleanly under stdout isolation.

        Caller-owned runtimes (``owns_runtime=False``) are left open so a
        shared runtime instance can outlive a single interview session.
        """
        self._initialized = False
        self._closed = True
        if not self._owns_runtime:
            return self._lifecycle.state
        wait_budget = (
            self._shutdown_wait_seconds
            if wait_timeout_seconds is None
            else float(wait_timeout_seconds)
        )
        return self._lifecycle.close(wait_timeout_seconds=wait_budget)

    def _ensure_initialized(self) -> None:
        if self._closed:
            raise RuntimeUnavailableError("LLMGateway session is closed")
        self._lifecycle.ensure_initialized(wait_timeout_seconds=self._shutdown_wait_seconds)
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
        """Run runtime generation via lifecycle coordinator with hung-worker bounds."""
        with self._hung_lock:
            if self._hung_workers >= _MAX_HUNG_WORKERS:
                raise RuntimeTimeoutError(
                    f"Gateway skipped {prompt.task_id}: {self._hung_workers} timed-out "
                    "worker thread(s) still running"
                )

        def _on_timeout_hung() -> None:
            with self._hung_lock:
                self._hung_workers += 1

        def _on_hung_finished() -> None:
            with self._hung_lock:
                self._hung_workers = max(0, self._hung_workers - 1)

        try:
            return self._lifecycle.run_generation(
                prompt,
                config,
                cancel_grace_seconds=self._cancel_grace_seconds,
                on_timeout_hung=_on_timeout_hung,
                on_hung_finished=_on_hung_finished,
            )
        except TypeError as exc:
            raise _OutputValidationError(str(exc)) from exc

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
            details = [
                {
                    "loc": list(err.get("loc", ())),
                    "type": err.get("type"),
                    "msg": err.get("msg"),
                }
                for err in exc.errors(include_url=False, include_input=False)
            ]
            get_gateway_logger().warning(
                "Schema validation details for %s: %s",
                task_spec.task_id,
                json.dumps(details, sort_keys=True),
            )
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
        return self._invoke_spec(task_spec, payload, timeout_seconds=timeout_seconds)

    def invoke_fact_grounding(
        self,
        payload: FactGroundingInput | Mapping[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> GatewayResponse:
        """Execute internal semantic fact-grounding task ``EV-01`` via gateway lifecycle."""
        return self._invoke_spec(
            FACT_GROUNDING_TASK_SPEC,
            payload,
            timeout_seconds=timeout_seconds,
        )

    def _invoke_spec(
        self,
        task_spec: ModelTaskSpec,
        payload: TaskInput | Mapping[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> GatewayResponse:
        task_id = task_spec.task_id
        validated_input = task_spec.input_model.model_validate(payload)
        gen_config = self._build_generation_config(task_spec, timeout_seconds)
        prompt = build_prompt(task_spec, validated_input)
        cache_key = self._compute_cache_key(task_spec, prompt, gen_config)

        cached_response = self._cache.get(cache_key)
        if cached_response is not None:
            self._record_diagnostic(
                task_spec.task_id, initialized=self.runtime_state == "ready",
                submitted=False, inferred=False,
                validated=not cached_response.fallback_used,
                fallback=cached_response.fallback_used, cached=True,
            )
            return cached_response.model_copy(update={"cached": True, "attempts": 0})

        attempts = 0
        initialized = False
        submitted = False
        inferred = False
        prompt_tokens: int | None = None
        tokens_generated: int | None = None
        prefill_ms: float | None = None
        decode_ms: float | None = None
        raw_total_ms: float | None = None
        grammar_cache_hit: bool | None = None
        call_t0 = time.monotonic()

        def _elapsed_ms() -> float:
            return round(max(0.0, (time.monotonic() - call_t0) * 1000.0), 2)

        for retry_idx in range(_MAX_CRASH_RETRIES + 1):
            attempts += 1
            try:
                self._ensure_initialized()
                initialized = True
                preflight_toks = self._lifecycle.preflight_context(prompt, gen_config)
                if preflight_toks is not None:
                    prompt_tokens = preflight_toks
                submitted = True
                raw = self._generate_with_timeout(prompt, gen_config)
                inferred = True
                if prompt_tokens is None and raw.prompt_tokens is not None:
                    prompt_tokens = raw.prompt_tokens
                tokens_generated = raw.tokens_generated
                prefill_ms = raw.prefill_ms
                decode_ms = raw.decode_ms
                raw_total_ms = raw.total_ms
                grammar_cache_hit = raw.grammar_cache_hit
                validated_output = self._parse_and_validate_output(task_spec, raw)
                validate_output_against_input(task_spec, validated_input, validated_output)
            except ContextOverflowError as exc:
                self._logger.warning("Context overflow on %s: %s", task_id, exc)
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"context_overflow: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    prompt_tokens=exc.prompt_tokens,
                    total_ms=_elapsed_ms(),
                    runtime_state=self.runtime_state,
                )
                return response
            except TokenizerError as exc:
                self._logger.warning("Tokenizer error on %s: %s", task_id, exc)
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"tokenizer_error: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    total_ms=_elapsed_ms(),
                    runtime_state=self.runtime_state,
                )
                return response
            except RuntimeBusyError as exc:
                self._logger.warning("Runtime context busy on %s: %s", task_id, exc)
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"runtime_busy: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    prompt_tokens=prompt_tokens,
                    total_ms=_elapsed_ms(),
                    runtime_busy=True,
                    runtime_state=self.runtime_state,
                )
                return response
            except RuntimeUnavailableError as exc:
                self._logger.warning("Runtime unavailable on %s: %s", task_id, exc)
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"runtime_unavailable: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    prompt_tokens=prompt_tokens,
                    total_ms=_elapsed_ms(),
                    runtime_state=self.runtime_state,
                )
                return response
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
                        self._lifecycle.restart(
                            wait_timeout_seconds=self._shutdown_wait_seconds
                        )
                        self._initialized = True
                    except Exception as restart_exc:  # noqa: BLE001
                        self._initialized = False
                        self._logger.error(
                            "Runtime restart failed on %s: %s", task_id, restart_exc
                        )
                        response = self._run_fallback(
                            task_spec,
                            validated_input,
                            attempts,
                            cache_key,
                            f"runtime_crash_restart_failed: {restart_exc}",
                        )
                        self._record_diagnostic(
                            task_spec.task_id,
                            initialized=initialized,
                            submitted=submitted,
                            inferred=inferred,
                            validated=False,
                            fallback=True,
                            prompt_tokens=prompt_tokens,
                            total_ms=_elapsed_ms(),
                            runtime_state=self.runtime_state,
                        )
                        return response
                    continue
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"runtime_crash_exhausted: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    prompt_tokens=prompt_tokens,
                    total_ms=_elapsed_ms(),
                    runtime_state=self.runtime_state,
                )
                return response
            except RuntimeTimeoutError as exc:
                self._logger.warning("Gateway timeout on %s: %s", task_id, exc)
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"timeout: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    prompt_tokens=prompt_tokens,
                    total_ms=_elapsed_ms(),
                    timed_out=True,
                    runtime_busy=self.runtime_state == "busy_timed_out",
                    runtime_state=self.runtime_state,
                )
                return response
            except _OutputValidationError as exc:
                self._logger.warning("Output validation failed on %s: %s", task_id, exc)
                response = self._run_fallback(
                    task_spec,
                    validated_input,
                    attempts,
                    cache_key,
                    f"invalid_output: {exc}",
                )
                self._record_diagnostic(
                    task_spec.task_id,
                    initialized=initialized,
                    submitted=submitted,
                    inferred=inferred,
                    validated=False,
                    fallback=True,
                    prompt_tokens=prompt_tokens,
                    tokens_generated=tokens_generated,
                    total_ms=raw_total_ms if raw_total_ms is not None else _elapsed_ms(),
                    prefill_ms=prefill_ms,
                    decode_ms=decode_ms,
                    runtime_state=self.runtime_state,
                    grammar_cache_hit=grammar_cache_hit,
                )
                return response

            response = GatewayResponse(
                task_id=task_spec.task_id,
                output=validated_output,
                fallback_used=False,
                cached=False,
                attempts=attempts,
                prompt_hash=cache_key,
                error_reason=None,
                evaluation_provenance=raw.evaluation_provenance,
            )
            self._cache[cache_key] = response
            self._record_diagnostic(
                task_spec.task_id,
                initialized=True,
                submitted=True,
                inferred=True,
                validated=True,
                fallback=False,
                prompt_tokens=prompt_tokens,
                tokens_generated=tokens_generated,
                total_ms=raw_total_ms if raw_total_ms is not None else _elapsed_ms(),
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                runtime_state=self.runtime_state,
                grammar_cache_hit=grammar_cache_hit,
            )
            return response

        # Defensive unreachable fallback guard
        return self._run_fallback(  # pragma: no cover
            task_spec,
            validated_input,
            attempts,
            cache_key,
            "runtime_crash_exhausted",
        )


def prompt_fits_context_budget(
    gateway: LLMGateway,
    task_spec: ModelTaskSpec,
    payload: TaskInput,
    *,
    fallback_max_user_chars: int = 8000,
) -> bool:
    """Return True when *payload* fits within ``n_ctx - max_tokens`` or char fallback."""
    prompt = build_prompt(task_spec, payload)
    runtime = gateway.runtime
    if runtime.n_ctx is not None:
        gateway.initialize()
    n_ctx = runtime.n_ctx
    if n_ctx is not None:
        tok_count = runtime.count_tokens(prompt)
        if (
            tok_count is None
            or isinstance(tok_count, bool)
            or not isinstance(tok_count, int)
            or tok_count < 0
        ):
            raise TokenizerError(
                f"Runtime {runtime.runtime_id!r} enforces n_ctx={n_ctx} but returned invalid token count: {tok_count!r}"
            )
        return tok_count + task_spec.max_tokens <= n_ctx
    return len(prompt.user_content) <= fallback_max_user_chars


__all__ = [
    "GatewayResponse",
    "LLMGateway",
    "TaskDiagnostic",
    "prompt_fits_context_budget",
    "validate_output_against_input",
]
