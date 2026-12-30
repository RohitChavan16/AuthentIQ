"""Read-only context-budget diagnostic for MT-01, MT-03, and MT-05 using an existing LlamaCppRuntime.

Never initializes a second model, closes the runtime, or invokes create_chat_completion() /
generate_cancellable() / any model generation method.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ai_interviewer.claims.matcher import (  # noqa: E402
    _build_scrubbed_sections_input,
    _select_project_sections,
    extract_and_match_projects,
)
from ai_interviewer.claims.verifier import atomize_bullet_claims, retrieve_claim_excerpts  # noqa: E402
from ai_interviewer.ingest import ingest_inputs  # noqa: E402
from ai_interviewer.llm_gateway.gateway import GatewayResponse, prompt_fits_context_budget  # noqa: E402
from ai_interviewer.llm_gateway.prompts import BuiltPrompt, build_prompt  # noqa: E402
from ai_interviewer.llm_gateway.runtime import (  # noqa: E402
    CancellationToken,
    GenerationConfig,
    LLMRuntime,
    LlamaCppRuntime,
    RawGeneration,
    RuntimeUnavailableError,
    TokenizerError,
)
from ai_interviewer.llm_gateway.tasks import MT01Input, MT03Input, MT05Input, get_task  # noqa: E402
from ai_interviewer.models import RepoInput  # noqa: E402
from ai_interviewer.repo_intel.git_inspector import inspect_git_repo  # noqa: E402
from ai_interviewer.repo_intel.graph_ranker import rank_repository_graph  # noqa: E402
from ai_interviewer.repo_intel.parser import parse_repository  # noqa: E402
from ai_interviewer.repo_intel.profiler import (  # noqa: E402
    MAX_EXCERPTS_PER_MT05_CALL,
    MAX_MT05_CALLS_PER_REPO,
    _build_ranked_excerpts,
    profile_repository,
)
from ai_interviewer.repo_intel.scanner import scan_repository  # noqa: E402
from ai_interviewer.state_evidence.validators import ValidationContext  # noqa: E402


class _BudgetOnlyRuntimeGuard(LLMRuntime):
    """Read-only runtime proxy delegating token counting while forbidding model init/generation."""

    def __init__(self, existing_runtime: LlamaCppRuntime) -> None:
        self._inner = existing_runtime
        self.count_tokens_calls = 0

    @property
    def runtime_id(self) -> str:
        return self._inner.runtime_id

    @property
    def requires_exclusive_context(self) -> bool:
        return self._inner.requires_exclusive_context

    @property
    def n_ctx(self) -> int | None:
        return self._inner.n_ctx

    def initialize(self) -> None:
        if getattr(self._inner, "_llama", None) is None:
            raise RuntimeUnavailableError(
                "Existing LlamaCppRuntime must already be initialized; refusing to load a new model."
            )

    def count_tokens(self, prompt: BuiltPrompt) -> int:
        self.count_tokens_calls += 1
        return self._inner.count_tokens(prompt)

    def generate(self, prompt: BuiltPrompt, config: GenerationConfig) -> RawGeneration:
        raise AssertionError("Model generation is forbidden in context-budget diagnostic")

    def generate_cancellable(
        self,
        prompt: BuiltPrompt,
        config: GenerationConfig,
        cancel_token: CancellationToken | None = None,
    ) -> RawGeneration:
        raise AssertionError("Model generation is forbidden in context-budget diagnostic")

    def restart(self) -> None:
        raise AssertionError("Runtime restart is forbidden in context-budget diagnostic")

    def close(self) -> None:
        raise AssertionError("Runtime close is forbidden in context-budget diagnostic")


class BudgetOnlyGateway:
    """Diagnostic-only gateway that delegates count_tokens() and blocks all invoke() generation."""

    def __init__(self, existing_runtime: LlamaCppRuntime) -> None:
        if not isinstance(existing_runtime, LlamaCppRuntime):
            raise TypeError(f"Expected LlamaCppRuntime, got {type(existing_runtime).__name__}")
        if getattr(existing_runtime, "_llama", None) is None:
            raise RuntimeUnavailableError(
                "Existing LlamaCppRuntime must already be initialized; refusing to load a new model."
            )
        self._runtime_guard = _BudgetOnlyRuntimeGuard(existing_runtime)
        self.blocked_invocations: list[str] = []

    @property
    def runtime(self) -> LLMRuntime:
        return self._runtime_guard

    def initialize(self) -> None:
        self._runtime_guard.initialize()

    def invoke(
        self,
        task_id: str,
        payload: Any,
        *,
        timeout_seconds: float | None = None,
    ) -> GatewayResponse:
        _ = timeout_seconds
        self.blocked_invocations.append(task_id)
        spec = get_task(task_id)
        validated_input = spec.input_model.model_validate(payload)
        fallback_out = spec.output_model.model_validate(spec.fallback_fn(validated_input))
        return GatewayResponse(
            task_id=spec.task_id,
            output=fallback_out,
            fallback_used=True,
            cached=False,
            attempts=0,
            prompt_hash="diagnostic_generation_disabled",
            error_reason="diagnostic_generation_disabled",
            evaluation_provenance="unverified",
        )


def _require_positive_tokens(runtime: LLMRuntime, prompt: BuiltPrompt) -> int:
    """Count tokens using *runtime* and reject None, bool, zero, or negative results."""
    tok = runtime.count_tokens(prompt)
    if tok is None or isinstance(tok, bool) or not isinstance(tok, int) or tok <= 0:
        raise TokenizerError(f"Expected positive integer token count, got {tok!r}")
    return tok


def _record_row(
    *,
    task_id: str,
    label: str,
    input_tokens: int,
    max_tokens: int,
    n_ctx: int,
    skipped_or_truncated: bool,
    detail: str | None = None,
    force_fail: bool = False,
) -> dict[str, Any]:
    total_required = input_tokens + max_tokens
    remaining_budget = n_ctx - total_required
    fits = (not force_fail) and (total_required <= n_ctx)
    return {
        "task_id": task_id,
        "chunk_or_case": label,
        "input_tokens": input_tokens,
        "max_tokens": max_tokens,
        "total_required": total_required,
        "n_ctx": n_ctx,
        "remaining_budget": remaining_budget,
        "fits": fits,
        "status": "PASS" if fits else "FAIL",
        "skipped_or_truncated": skipped_or_truncated,
        "failure_reason": None if fits else (detail or f"context_overflow:{total_required}>{n_ctx}"),
        "detail": detail,
    }


def diagnose_candidate_budgets(
    runtime: LlamaCppRuntime,
    *,
    candidate_dir: Path = _REPO_ROOT / "starter-kit" / "candidates" / "candidate_01",
    n_ctx: int = 4096,
) -> dict[str, Any]:
    """Measure MT-01, MT-03, and MT-05 prompt token budgets against an already-loaded LlamaCppRuntime."""
    budget_gw = BudgetOnlyGateway(runtime)
    if runtime.n_ctx is None:
        raise ValueError("Real runtime must report non-None n_ctx")
    if runtime.n_ctx != n_ctx:
        raise ValueError(f"Expected runtime.n_ctx={n_ctx}, got {runtime.n_ctx}")

    # Verify Qwen/registered chat formatter is active on the real runtime (never raw-text fallback).
    formatter, has_configured_format = runtime._resolve_chat_formatter(runtime._llama)  # noqa: SLF001
    qwen_chat_formatter_verified = formatter is not None and has_configured_format

    meta = json.loads((candidate_dir / "candidate.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    skipped_or_truncated_events: list[dict[str, Any]] = []
    llm_stages_skipped: list[str] = [
        "MT-01_inference_and_tech_enrichment",
        "MT-02_claim_atomization",
        "MT-03_inference",
        "MT-05_inference",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        repo_inputs: list[RepoInput] = []
        build_entries: list[dict[str, Any]] = []
        for r in meta["repos"]:
            dest = tmp_path / r["name"]
            subprocess.run(
                ["git", "clone", "--quiet", str(candidate_dir / r["bundle"]), str(dest)],
                check=True,
                capture_output=True,
            )
            repo_inputs.append(RepoInput(name=r["name"], url=r["url"], path=str(dest)))
        for b in meta.get("build_results", []):
            build_entries.append(
                {
                    "repo": b["repo"],
                    "status": b["status"],
                    "environment": b["environment"],
                    "build_command": b["build_command"],
                    "build_exit_code": b["build_exit_code"],
                    "build_log_path": str(candidate_dir / b["build_log"]),
                    "run_command": b["run_command"],
                    "run_exit_code": b["run_exit_code"],
                    "run_output_path": str(candidate_dir / b["run_output"]) if b.get("run_output") else None,
                }
            )

        ingestion = ingest_inputs(
            resume_text_path=str(candidate_dir / meta["resume"]["text"]),
            resume_pdf_path=str(candidate_dir / meta["resume"]["pdf"]),
            job_description_path=str(candidate_dir / meta["job_description"]),
            build_results=build_entries,
        )

        # --- 1. MT-01: production section/line chunking ---
        mt01_spec = get_task("MT-01")
        segmented = ingestion.segmented_resume
        selected_sections = _select_project_sections(segmented)
        scrubbed_all = _build_scrubbed_sections_input(segmented, selected_sections)
        mt01_chunks: list[str] = []
        mt01_skipped_lines = 0

        if scrubbed_all.strip():
            if prompt_fits_context_budget(budget_gw, mt01_spec, MT01Input(scrubbed_resume_sections=scrubbed_all)):  # type: ignore[arg-type]
                mt01_chunks = [scrubbed_all]
            else:
                sec_texts = [
                    txt
                    for sec in selected_sections
                    if (txt := _build_scrubbed_sections_input(segmented, [sec])).strip()
                ]
                buf: list[str] = []
                for sec_txt in sec_texts:
                    cand = "\n\n".join([*buf, sec_txt]) if buf else sec_txt
                    if prompt_fits_context_budget(budget_gw, mt01_spec, MT01Input(scrubbed_resume_sections=cand)):  # type: ignore[arg-type]
                        buf.append(sec_txt)
                        continue
                    if buf:
                        mt01_chunks.append("\n\n".join(buf))
                        buf = []
                    if prompt_fits_context_budget(budget_gw, mt01_spec, MT01Input(scrubbed_resume_sections=sec_txt)):  # type: ignore[arg-type]
                        buf = [sec_txt]
                    else:
                        line_buf: list[str] = []
                        for ln in sec_txt.splitlines():
                            if not ln.strip():
                                continue
                            ln_cand = "\n".join([*line_buf, ln]) if line_buf else ln
                            if prompt_fits_context_budget(budget_gw, mt01_spec, MT01Input(scrubbed_resume_sections=ln_cand)):  # type: ignore[arg-type]
                                line_buf.append(ln)
                            else:
                                if line_buf:
                                    mt01_chunks.append("\n".join(line_buf))
                                    line_buf = []
                                if prompt_fits_context_budget(budget_gw, mt01_spec, MT01Input(scrubbed_resume_sections=ln)):  # type: ignore[arg-type]
                                    line_buf = [ln]
                                else:
                                    mt01_skipped_lines += 1
                                    skipped_or_truncated_events.append(
                                        {
                                            "task_id": "MT-01",
                                            "reason": "single_line_exceeds_budget",
                                            "candidate_id": meta["id"],
                                            "line_chars": len(ln),
                                        }
                                    )
                        if line_buf:
                            mt01_chunks.append("\n".join(line_buf))
                if buf:
                    mt01_chunks.append("\n\n".join(buf))

            if not mt01_chunks:
                raw_tokens = _require_positive_tokens(
                    budget_gw.runtime,
                    build_prompt(mt01_spec, MT01Input(scrubbed_resume_sections=scrubbed_all)),
                )
                rows.append(
                    _record_row(
                        task_id="MT-01",
                        label=f"{meta['id']}:no_valid_chunk",
                        input_tokens=raw_tokens,
                        max_tokens=mt01_spec.max_tokens,
                        n_ctx=n_ctx,
                        skipped_or_truncated=True,
                        detail=f"no_valid_chunk_created (skipped_lines={mt01_skipped_lines})",
                        force_fail=True,
                    )
                )
            else:
                for idx, chunk in enumerate(mt01_chunks):
                    p = build_prompt(mt01_spec, MT01Input(scrubbed_resume_sections=chunk))
                    rows.append(
                        _record_row(
                            task_id="MT-01",
                            label=f"{meta['id']}:chunk_{idx}",
                            input_tokens=_require_positive_tokens(budget_gw.runtime, p),
                            max_tokens=mt01_spec.max_tokens,
                            n_ctx=n_ctx,
                            skipped_or_truncated=mt01_skipped_lines > 0,
                            detail=f"skipped_lines={mt01_skipped_lines}" if mt01_skipped_lines else None,
                        )
                    )

        # --- 2. MT-05: production _build_ranked_excerpts + greedy token packing ---
        mt05_spec = get_task("MT-05")
        profiles = []
        for repo_in in repo_inputs:
            git_res = inspect_git_repo(repo_in.name, repo_in.path, identity=ingestion.identity)
            scan_res = scan_repository(git_res)
            parse_res = parse_repository(scan_res)
            rank_res = rank_repository_graph(parse_res)
            excerpts, _prov = _build_ranked_excerpts(
                repo_name=repo_in.name,
                parse_result=parse_res,
                scan_result=scan_res,
                graph_rank=rank_res,
                max_excerpts=MAX_MT05_CALLS_PER_REPO * MAX_EXCERPTS_PER_MT05_CALL,
            )
            batches: list[list[Any]] = []
            cur: list[Any] = []
            skipped_single_ids: list[str] = []
            truncated_mt05 = False
            for idx, ex in enumerate(excerpts):
                if len(cur) < MAX_EXCERPTS_PER_MT05_CALL and prompt_fits_context_budget(
                    budget_gw, mt05_spec, MT05Input(excerpts=[*cur, ex])  # type: ignore[arg-type]
                ):
                    cur.append(ex)
                    continue
                if cur:
                    batches.append(cur)
                    cur = []
                    if len(batches) >= MAX_MT05_CALLS_PER_REPO:
                        truncated_mt05 = True
                        skipped_or_truncated_events.append(
                            {
                                "task_id": "MT-05",
                                "reason": "mt05_context_budget_truncated",
                                "repo": repo_in.name,
                                "remaining_excerpts": len(excerpts) - idx,
                            }
                        )
                        break
                if prompt_fits_context_budget(budget_gw, mt05_spec, MT05Input(excerpts=[ex])):  # type: ignore[arg-type]
                    cur = [ex]
                else:
                    skipped_single_ids.append(ex.excerpt_id)
                    skipped_or_truncated_events.append(
                        {
                            "task_id": "MT-05",
                            "reason": "mt05_single_excerpt_exceeds_budget",
                            "repo": repo_in.name,
                            "excerpt_id": ex.excerpt_id,
                        }
                    )
                if idx == len(excerpts) - 1 and cur and len(batches) >= MAX_MT05_CALLS_PER_REPO:
                    truncated_mt05 = True
                    cur = []
            if cur and len(batches) < MAX_MT05_CALLS_PER_REPO:
                batches.append(cur)

            if excerpts and not batches:
                first_tokens = _require_positive_tokens(
                    budget_gw.runtime,
                    build_prompt(mt05_spec, MT05Input(excerpts=[excerpts[0]])),
                )
                rows.append(
                    _record_row(
                        task_id="MT-05",
                        label=f"{repo_in.name}:no_valid_batch",
                        input_tokens=first_tokens,
                        max_tokens=mt05_spec.max_tokens,
                        n_ctx=n_ctx,
                        skipped_or_truncated=True,
                        detail=f"no_valid_batch_created (skipped_single={skipped_single_ids})",
                        force_fail=True,
                    )
                )
            else:
                for b_idx, batch in enumerate(batches):
                    p = build_prompt(mt05_spec, MT05Input(excerpts=batch))
                    rows.append(
                        _record_row(
                            task_id="MT-05",
                            label=f"{repo_in.name}:batch_{b_idx}({len(batch)} excerpts)",
                            input_tokens=_require_positive_tokens(budget_gw.runtime, p),
                            max_tokens=mt05_spec.max_tokens,
                            n_ctx=n_ctx,
                            skipped_or_truncated=bool(skipped_single_ids or truncated_mt05),
                            detail=f"total_ranked={len(excerpts)}, skipped_single={len(skipped_single_ids)}, truncated={truncated_mt05}",
                        )
                    )
            profiles.append(
                profile_repository(
                    repo_in,
                    identity=ingestion.identity,
                    gateway=budget_gw,  # type: ignore[arg-type]
                    max_mt05_calls=0,
                )
            )

        # --- 3. MT-03: deterministic extraction + matching + bullet fallback claims ---
        mt03_spec = get_task("MT-03")
        val_ctx = ValidationContext(
            resume_text=ingestion.raw_resume_text,
            repo_paths={r.name: Path(r.path) for r in repo_inputs},
        )
        matched = extract_and_match_projects(
            ingestion, repo_inputs, profiles, gateway=budget_gw, validation_context=val_ctx  # type: ignore[arg-type]
        )
        for m_rec in matched.projects:
            repo_name = m_rec.project.repo_name
            if repo_name is None:
                continue
            prof = next(p for p in profiles if p.repo_name == repo_name)
            repo_path = Path(next(r.path for r in repo_inputs if r.name == repo_name))
            for b_idx, bullet in enumerate(m_rec.extracted.bullets):
                atoms, *_ = atomize_bullet_claims(
                    bullet, val_ctx, gateway=budget_gw, allow_mt02_call=False  # type: ignore[arg-type]
                )
                for a_idx, atom in enumerate(atoms):
                    excerpts, _ = retrieve_claim_excerpts(
                        atom.claim_quote,
                        atom.claim_type,
                        m_rec,
                        prof,
                        val_ctx,
                        repo_path=repo_path,
                    )
                    if not excerpts:
                        continue
                    packed = []
                    for ex in excerpts:
                        if prompt_fits_context_budget(
                            budget_gw, mt03_spec, MT03Input(claim_text=atom.claim_quote, excerpts=[*packed, ex])  # type: ignore[arg-type]
                        ):
                            packed.append(ex)
                    if not packed:
                        p_one = build_prompt(mt03_spec, MT03Input(claim_text=atom.claim_quote, excerpts=[excerpts[0]]))
                        skipped_or_truncated_events.append(
                            {
                                "task_id": "MT-03",
                                "reason": "mt03_context_budget_exceeded",
                                "repo": repo_name,
                                "claim_ref": f"b{b_idx}_a{a_idx}",
                            }
                        )
                        rows.append(
                            _record_row(
                                task_id="MT-03",
                                label=f"{repo_name}:b{b_idx}_a{a_idx}(0/{len(excerpts)})",
                                input_tokens=_require_positive_tokens(budget_gw.runtime, p_one),
                                max_tokens=mt03_spec.max_tokens,
                                n_ctx=n_ctx,
                                skipped_or_truncated=True,
                                detail="no_valid_excerpt_packed_all_exceeded_budget",
                                force_fail=True,
                            )
                        )
                        continue
                    if len(packed) < len(excerpts):
                        skipped_or_truncated_events.append(
                            {
                                "task_id": "MT-03",
                                "reason": "mt03_excerpts_truncated_by_budget",
                                "repo": repo_name,
                                "claim_ref": f"b{b_idx}_a{a_idx}",
                                "packed": len(packed),
                                "retrieved": len(excerpts),
                            }
                        )
                    p = build_prompt(mt03_spec, MT03Input(claim_text=atom.claim_quote, excerpts=packed))
                    rows.append(
                        _record_row(
                            task_id="MT-03",
                            label=f"{repo_name}:b{b_idx}_a{a_idx}({len(packed)}/{len(excerpts)})",
                            input_tokens=_require_positive_tokens(budget_gw.runtime, p),
                            max_tokens=mt03_spec.max_tokens,
                            n_ctx=n_ctx,
                            skipped_or_truncated=len(packed) < len(excerpts),
                        )
                    )

    task_summary: dict[str, dict[str, Any]] = {}
    for tid in ("MT-01", "MT-03", "MT-05"):
        t_rows = [r for r in rows if r["task_id"] == tid]
        if not t_rows:
            task_summary[tid] = {
                "prompts_checked": 0,
                "prompts_fitting": 0,
                "prompts_exceeding": 0,
                "status": "NOT TESTED",
                "prerequisite_note": "No prompts generated or prerequisite LLM stage skipped.",
            }
        else:
            fit_cnt = sum(1 for r in t_rows if r["fits"])
            fail_cnt = len(t_rows) - fit_cnt
            # MT-03 depends on skipped MT-01/MT-02 LLM stages, so full production MT-03 is NOT TESTED
            # unless those stages ran; budget rows still report FAIL if any row exceeds n_ctx.
            if fail_cnt > 0:
                t_status = "FAIL"
            elif tid == "MT-03":
                t_status = "NOT TESTED"
            else:
                t_status = "PASS"
            task_summary[tid] = {
                "prompts_checked": len(t_rows),
                "prompts_fitting": fit_cnt,
                "prompts_exceeding": fail_cnt,
                "status": t_status,
                "prerequisite_note": (
                    "Measured using deterministic fallback claims (MT-01/MT-02 LLM stages skipped)."
                    if tid == "MT-03"
                    else (
                        "Prompt budget only; MT-01 inference and tech enrichment skipped."
                        if tid == "MT-01"
                        else None
                    )
                ),
            }

    prompts_exceeding = sum(1 for r in rows if not r["fits"])
    prompts_fitting = sum(1 for r in rows if r["fits"])
    if prompts_exceeding > 0 or not rows:
        overall_status = "FAIL" if prompts_exceeding > 0 else "NOT TESTED"
    elif any(s["status"] == "NOT TESTED" for s in task_summary.values()) or llm_stages_skipped:
        overall_status = "NOT TESTED"
    else:
        overall_status = "PASS"

    return {
        "candidate_id": meta["id"],
        "n_ctx": n_ctx,
        "overall_status": overall_status,
        "all_passed": overall_status == "PASS",
        "qwen_chat_formatter_verified": qwen_chat_formatter_verified,
        "summary": {
            "total_prompts_checked": len(rows),
            "prompts_fitting_context": prompts_fitting,
            "prompts_exceeding_context": prompts_exceeding,
            "skipped_or_truncated_count": len(skipped_or_truncated_events),
            "llm_stages_skipped": llm_stages_skipped,
            "blocked_gateway_invocations": list(budget_gw.blocked_invocations),
            "qwen_token_counting_verified": qwen_chat_formatter_verified,
        },
        "task_summary": task_summary,
        "skipped_or_truncated_events": skipped_or_truncated_events,
        "rows": rows,
    }
