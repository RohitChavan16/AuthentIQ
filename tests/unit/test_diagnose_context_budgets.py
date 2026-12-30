"""Unit tests for scripts/diagnose_context_budgets.py (zero model loading)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import diagnose_context_budgets as diag  # noqa: E402
from ai_interviewer.llm_gateway.runtime import LlamaCppRuntime, RuntimeConfig  # noqa: E402


def _make_loaded_fake_runtime(tmp_path: Path, *, n_ctx: int = 4096, chars_per_token: int = 4) -> tuple[LlamaCppRuntime, list[str]]:
    model_file = tmp_path / "dummy.gguf"
    model_file.write_bytes(b"GGUF")
    calls: list[str] = []

    class _Formatter:
        def to_chat_handler(self):
            fmt = self

            def _handler(*, messages, **_kw):
                return fmt(messages=messages)

            return _handler

        def __call__(self, *, messages):
            rendered = (
                f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
                f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            return SimpleNamespace(prompt=rendered, added_special=True)

    fmt = _Formatter()

    class _FakeLlama:
        def __init__(self, **_kwargs) -> None:
            self.chat_handler = None
            self.chat_format = "chat_template.default"
            self._chat_handlers = {"chat_template.default": fmt.to_chat_handler()}

        def n_ctx(self) -> int:
            return n_ctx

        def tokenize(self, text_bytes: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
            _ = (add_bos, special)
            calls.append("tokenize")
            return list(range(max(1, (len(text_bytes) + chars_per_token - 1) // chars_per_token)))

        def create_chat_completion(self, **_kwargs):
            calls.append("create_chat_completion")
            raise AssertionError("create_chat_completion must never be called")

    rt = LlamaCppRuntime(
        RuntimeConfig(backend="llama_cpp", model_path=str(model_file), n_ctx=n_ctx, require_gpu_offload=False),
        llama_module_loader=lambda: SimpleNamespace(__version__="0.3.38", Llama=_FakeLlama),
    )
    rt.initialize()
    return rt, calls


def test_budget_only_gateway_never_invokes_generation_and_delegates_count_tokens(tmp_path: Path) -> None:
    rt, calls = _make_loaded_fake_runtime(tmp_path)
    gw = diag.BudgetOnlyGateway(rt)
    gw.initialize()

    resp = gw.invoke("MT-01", {"scrubbed_resume_sections": "# Demo\n- Built Python tool"})
    assert resp.fallback_used is True
    assert resp.error_reason == "diagnostic_generation_disabled"
    assert gw.blocked_invocations == ["MT-01"]
    assert "create_chat_completion" not in calls

    from ai_interviewer.llm_gateway.prompts import build_prompt
    from ai_interviewer.llm_gateway.tasks import MT06Input, get_task

    p = build_prompt(get_task("MT-06"), MT06Input(question_text="How does WAL work?"))
    assert gw.runtime.count_tokens(p) == rt.count_tokens(p)
    assert "tokenize" in calls


def test_diagnose_candidate_budgets_uses_repo_name_reports_skipped_and_never_claims_pass(tmp_path: Path) -> None:
    cand1 = Path("starter-kit/candidates/candidate_01")
    if not cand1.is_dir():
        pytest.skip("starter-kit/candidates/candidate_01 not present")

    rt, calls = _make_loaded_fake_runtime(tmp_path, n_ctx=4096)
    report = diag.diagnose_candidate_budgets(rt, candidate_dir=cand1, n_ctx=4096)

    assert "create_chat_completion" not in calls
    assert report["qwen_chat_formatter_verified"] is True
    assert report["all_passed"] is False
    assert report["overall_status"] == "NOT TESTED"
    assert report["task_summary"]["MT-03"]["status"] == "NOT TESTED"
    assert report["summary"]["total_prompts_checked"] >= 3
    assert "MT-01_inference_and_tech_enrichment" in report["summary"]["llm_stages_skipped"]
    assert "MT-01" in report["summary"]["blocked_gateway_invocations"]
    assert (
        report["task_summary"]["MT-01"]["prerequisite_note"]
        == "Prompt budget only; MT-01 inference and tech enrichment skipped."
    )


def test_oversized_prompt_is_rejected_with_fail_status(tmp_path: Path) -> None:
    cand1 = Path("starter-kit/candidates/candidate_01")
    if not cand1.is_dir():
        pytest.skip("starter-kit/candidates/candidate_01 not present")

    # Tight n_ctx=600 (< max_tokens + input) forces context budget failure
    rt, calls = _make_loaded_fake_runtime(tmp_path, n_ctx=600, chars_per_token=1)
    report = diag.diagnose_candidate_budgets(rt, candidate_dir=cand1, n_ctx=600)

    assert "create_chat_completion" not in calls
    assert report["all_passed"] is False
    assert report["overall_status"] == "FAIL"
    assert report["summary"]["prompts_exceeding_context"] >= 1
    assert any(r["status"] == "FAIL" and r["fits"] is False for r in report["rows"])


@pytest.mark.parametrize("bad_value", [None, True, False, 0, -5])
def test_require_positive_tokens_rejects_invalid_values(tmp_path: Path, bad_value: object) -> None:
    from ai_interviewer.llm_gateway.prompts import build_prompt
    from ai_interviewer.llm_gateway.runtime import TokenizerError
    from ai_interviewer.llm_gateway.tasks import MT06Input, get_task

    rt, _ = _make_loaded_fake_runtime(tmp_path)
    rt.count_tokens = lambda _prompt: bad_value  # type: ignore[method-assign,assignment]
    p = build_prompt(get_task("MT-06"), MT06Input(question_text="Check?"))
    with pytest.raises(TokenizerError, match="Expected positive integer token count"):
        diag._require_positive_tokens(rt, p)  # noqa: SLF001


def test_require_positive_tokens_accepts_positive_int(tmp_path: Path) -> None:
    from ai_interviewer.llm_gateway.prompts import build_prompt
    from ai_interviewer.llm_gateway.tasks import MT06Input, get_task

    rt, _ = _make_loaded_fake_runtime(tmp_path)
    p = build_prompt(get_task("MT-06"), MT06Input(question_text="Check?"))
    tok = diag._require_positive_tokens(rt, p)  # noqa: SLF001
    assert isinstance(tok, int) and not isinstance(tok, bool) and tok > 0
