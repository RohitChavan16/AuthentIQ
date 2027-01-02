"""Standalone Priority 3B Real-Model (Qwen2.5-7B-Instruct Q4_K_M) Assessment Validation Runner.

Exercises actual Qwen inference through the committed AuthentIQ assessment pipeline
(start -> suggest -> asked -> record -> notes -> report) across scenarios S1-S6.

Usage on Kaggle Tesla T4:
    /kaggle/working/authentiq-venv/bin/python scripts/validate_priority3b_t4.py \
      --runtime llama_cpp \
      --model-path /kaggle/input/YOUR_DATASET/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
      --n-ctx 4096 --n-batch 512 --n-gpu-layers -1 --flash-attn true

Dry-run wiring check (mock only; does NOT validate real-model semantics):
    .venv/Scripts/python.exe scripts/validate_priority3b_t4.py --runtime mock
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

for _offline_var in (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "LLAMA_CPP_OFFLINE",
):
    os.environ[_offline_var] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
STARTER_KIT_DIR = REPO_ROOT / "starter-kit"
for _p in (str(SRC_DIR), str(STARTER_KIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ai_interviewer.copilot import AuthentIQCopilot  # noqa: E402
from ai_interviewer.judgment.levels import scope_key  # noqa: E402
from ai_interviewer.llm_gateway.runtime import RuntimeConfig, runtime_config_from_environment  # noqa: E402
from ai_interviewer.planner.selector import SelectedSuggestion  # noqa: E402
from harness import candidate as cand_mod  # noqa: E402


CANDIDATE_01_DIR = STARTER_KIT_DIR / "candidates" / "candidate_01"
SHARED_JD_PATH = STARTER_KIT_DIR / "ranking" / "job_description.md"
RECORD_LATENCY_LIMIT_SECONDS = 20.0


def _log(msg: str) -> None:
    sys.stderr.write(f"[validate_priority3b_t4] {msg}\n")
    sys.stderr.flush()


def _build_runtime_config(args: argparse.Namespace) -> RuntimeConfig:
    env = os.environ.copy()
    env["AUTHENTIQ_RUNTIME_BACKEND"] = args.runtime
    if args.model_path:
        env["AUTHENTIQ_MODEL_PATH"] = args.model_path
    elif args.runtime == "mock":
        env.pop("AUTHENTIQ_MODEL_PATH", None)
    if args.n_ctx is not None:
        env["AUTHENTIQ_N_CTX"] = str(args.n_ctx)
    if args.n_gpu_layers is not None:
        env["AUTHENTIQ_N_GPU_LAYERS"] = str(args.n_gpu_layers)
    if args.n_batch is not None:
        env["AUTHENTIQ_N_BATCH"] = str(args.n_batch)
    if args.flash_attn is not None:
        env["AUTHENTIQ_FLASH_ATTN"] = str(args.flash_attn)
    cfg = runtime_config_from_environment(env)
    if args.runtime == "llama_cpp" and not cfg.model_path:
        raise ValueError("--model-path (or AUTHENTIQ_MODEL_PATH) is required for --runtime llama_cpp.")
    return cfg


def _attach_scenario_log_handler(log_path: Path) -> tuple[logging.Handler, list[logging.Logger]]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    targets = [
        logging.getLogger("ai_interviewer"),
        logging.getLogger("ai_interviewer.llm_gateway"),
        logging.getLogger("ai_interviewer.state_evidence.ledger"),
        logging.getLogger("ai_interviewer.repo_intel.profiler"),
    ]
    for lg in targets:
        lg.addHandler(handler)
        if lg.level == logging.NOTSET or lg.level > logging.INFO:
            lg.setLevel(logging.INFO)
    return handler, targets


def _detach_scenario_log_handler(handler: logging.Handler, targets: list[logging.Logger]) -> None:
    for lg in targets:
        lg.removeHandler(handler)
    handler.close()


def _select_planned_question(copilot: AuthentIQCopilot, template_id: str, *, prefer_repo: str = "selfchat") -> Any | None:
    prep = copilot.preparation_state
    if prep is None or prep.question_pool is None:
        return None
    pool = prep.question_pool
    candidates = [
        pq
        for pq in (*pool.questions, *pool.all_candidates, *pool.standby_probes)
        if pool.template_ids_by_pq_id.get(pq.pq_id) == template_id
        and pq.expected_facts
        and any(f.grounding is not None and f.grounding.assessable for f in pq.expected_facts)
    ]
    if not candidates:
        return None
    for pq in candidates:
        if any(getattr(a, "repo", None) == prefer_repo for f in pq.expected_facts for a in f.anchors):
            return pq
    return candidates[0]


def _serialize_ledger(copilot: AuthentIQCopilot) -> list[dict[str, Any]]:
    ledger = copilot._adapter._ledger  # noqa: SLF001
    if ledger is None:
        return []
    return [item.model_dump(mode="json") for item in ledger.items()]


def _serialize_judgment_summary(copilot: AuthentIQCopilot) -> dict[str, Any]:
    j_state = copilot.judgment_state
    finalized = copilot.finalize_judgment()
    if j_state is None or finalized is None:
        return {}
    return {
        "candidate_understanding": finalized.candidate_understanding.model_dump(mode="json"),
        "candidate_design_reasoning": finalized.candidate_design_reasoning.model_dump(mode="json"),
        "understanding_assessments": [u.model_dump(mode="json") for u in finalized.understanding_assessments],
        "design_reasoning_assessments": [d.model_dump(mode="json") for d in finalized.design_reasoning_assessments],
        "contribution_assessments": {
            k: v.model_dump(mode="json") for k, v in j_state.contribution_assessments.items()
        },
        "attribution_assessments": {
            k: v.model_dump(mode="json") for k, v in j_state.attribution_assessments.items()
        },
        "unassigned_turn_evaluations": list(j_state.unassigned_turn_evaluations),
        "evidence_links_count": len(j_state.evidence_links),
    }


def _run_single_turn_scenario(
    *,
    scenario_id: str,
    group: str,
    description: str,
    cfg: RuntimeConfig,
    stage_dir: Path,
    log_path: Path,
    question_mode: str,
    template_id: str | None,
    adhoc_question: str | None,
    answer_text: str,
    evaluator_fn: Any,
) -> dict[str, Any]:
    """Run an isolated AuthentIQCopilot session for one controlled scenario."""
    handler, loggers = _attach_scenario_log_handler(log_path)
    t_start_wall = time.monotonic()
    result: dict[str, Any] = {
        "scenario_id": scenario_id,
        "group": group,
        "description": description,
        "question_mode": question_mode,
        "template_id": template_id,
        "runtime_backend": cfg.backend,
        "protocol_success": False,
        "semantic_status": "not_executed",
        "semantic_reason": "",
        "timings_seconds": {},
        "exceeded_20s_record": False,
        "question_asked": None,
        "candidate_answer": answer_text,
        "feedback": None,
        "notes": None,
        "report": None,
        "asked_record": None,
        "turn_evaluation": None,
        "evidence_ledger": [],
        "judgment_summary": {},
        "error": None,
    }
    copilot: AuthentIQCopilot | None = None
    try:
        cand_obj = cand_mod.load_candidate(str(CANDIDATE_01_DIR))
        run_stage = stage_dir / scenario_id
        run_stage.mkdir(parents=True, exist_ok=True)
        data_dir, _ = cand_mod.prepare_run_folder(cand_obj, str(run_stage))
        start_params = cand_mod.start_params(cand_obj, data_root=data_dir, interview_mode="copilot")
        start_params["job_description"] = {"path": str(SHARED_JD_PATH)}

        copilot = AuthentIQCopilot(runtime_config=cfg)
        t0 = time.monotonic()
        brief = copilot.start(**start_params)
        result["timings_seconds"]["start"] = round(time.monotonic() - t0, 4)
        result["runtime_identity"] = copilot.runtime_identity
        result["brief_summary"] = brief.get("summary")

        t1 = time.monotonic()
        sug = copilot.suggest()
        result["timings_seconds"]["suggest"] = round(time.monotonic() - t1, 4)

        if question_mode == "planned":
            assert template_id is not None
            pq = _select_planned_question(copilot, template_id)
            if pq is None:
                result["semantic_status"] = "not_executed"
                result["semantic_reason"] = f"No assessable planned question found for {template_id} in pool."
                return result
            copilot._outstanding_suggestion = SelectedSuggestion(  # noqa: SLF001
                question=pq,
                reason=pq.reason,
                directive="controlled_scenario",
                template_id=template_id,
                is_repo_grounded=True,
                grounding_mode="repo_grounded",
            )
            q_text = pq.text
        else:
            assert adhoc_question is not None
            q_text = adhoc_question
            _ = sug

        result["question_asked"] = q_text
        t2 = time.monotonic()
        copilot.asked(q_text)
        result["timings_seconds"]["asked"] = round(time.monotonic() - t2, 4)

        t3 = time.monotonic()
        fb = copilot.record(answer_text)
        rec_sec = time.monotonic() - t3
        result["timings_seconds"]["record"] = round(rec_sec, 4)
        result["exceeded_20s_record"] = rec_sec > RECORD_LATENCY_LIMIT_SECONDS
        result["feedback"] = fb

        t4 = time.monotonic()
        notes = copilot.notes()
        result["timings_seconds"]["notes"] = round(time.monotonic() - t4, 4)
        result["notes"] = notes

        t5 = time.monotonic()
        report = copilot.report()
        result["timings_seconds"]["report"] = round(time.monotonic() - t5, 4)
        result["report"] = report

        result["asked_record"] = (
            copilot.asked_history[-1].model_dump(mode="json") if copilot.asked_history else None
        )
        result["turn_evaluation"] = (
            copilot.turn_evaluation_history[-1].model_dump(mode="json")
            if copilot.turn_evaluation_history
            else None
        )
        result["evidence_ledger"] = _serialize_ledger(copilot)
        result["judgment_summary"] = _serialize_judgment_summary(copilot)
        result["protocol_success"] = True

        sem_status, sem_reason = evaluator_fn(result, copilot)
        result["semantic_status"] = sem_status
        result["semantic_reason"] = sem_reason
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        result["semantic_status"] = "failed"
        result["semantic_reason"] = f"Unhandled exception: {type(exc).__name__}: {exc}"
    finally:
        result["timings_seconds"]["total_wall"] = round(time.monotonic() - t_start_wall, 4)
        if copilot is not None and copilot._adapter._gateway is not None:  # noqa: SLF001
            copilot._adapter._gateway.close()  # noqa: SLF001
        _detach_scenario_log_handler(handler, loggers)
    return result


# ---------------------------------------------------------------------------
# Scenario Semantic Evaluators (Never infer pass from exit code alone)
# ---------------------------------------------------------------------------


def _eval_s1_accurate(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')}); real inference did not complete."
    u_lvl = (((res["report"] or {}).get("skills") or {}).get("understanding") or {}).get("level")
    ans_evs = [e for e in res["evidence_ledger"] if e.get("source_type") == "answer"]
    if u_lvl is not None and u_lvl >= 1 and ans_evs:
        return "passed", f"Accurate understanding grounded {len(ans_evs)} EvidenceItem(s) -> understanding level {u_lvl}."
    return "failed", f"Expected understanding level >= 1 and answer EvidenceItem, got level={u_lvl}, ans_evs={len(ans_evs)}."


def _eval_s1_partial(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    u_lvl = (((res["report"] or {}).get("skills") or {}).get("understanding") or {}).get("level")
    statuses = [f.get("status") for f in ((turn.get("evaluation") or {}).get("fact_results") or [])]
    if u_lvl is None and any(s in ("partial", "absent") for s in statuses):
        return "passed", f"Partial explanation did not inflate understanding level (statuses={statuses}, level=None)."
    return "failed", f"Partial explanation unexpectedly yielded level={u_lvl} (statuses={statuses})."


def _eval_s1_fluent_wrong(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    u_lvl = (((res["report"] or {}).get("skills") or {}).get("understanding") or {}).get("level")
    ans_evs = [e for e in res["evidence_ledger"] if e.get("source_type") == "answer"]
    statuses = [f.get("status") for f in ((turn.get("evaluation") or {}).get("fact_results") or [])]
    if u_lvl is None and not ans_evs:
        return "passed", f"Fluent-but-wrong answer rejected (statuses={statuses}, level=None, 0 answer EvidenceItems)."
    return "failed", f"Fluent-but-wrong answer was rewarded (level={u_lvl}, statuses={statuses}, ans_evs={len(ans_evs)})."


def _eval_s2_rationale(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    dr_lvl = (((res["report"] or {}).get("skills") or {}).get("design_reasoning") or {}).get("level")
    own_lvl = (((res["report"] or {}).get("skills") or {}).get("ownership") or {}).get("level")
    if dr_lvl == 3 and own_lvl is None:
        return "passed", "QT-3 rationale/trade-off awarded design_reasoning level 3; ownership remains null."
    return "failed", f"Expected design_reasoning=3 and ownership=None, got dr={dr_lvl}, own={own_lvl}."


def _eval_s2_descriptive(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    dr_lvl = (((res["report"] or {}).get("skills") or {}).get("design_reasoning") or {}).get("level")
    if dr_lvl is None:
        return "passed", "Descriptive-only QT-3 answer did not receive design_reasoning level 3."
    return "failed", f"Descriptive-only QT-3 answer received inflated design_reasoning level {dr_lvl}."


def _eval_s3_adaptation(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    dr_lvl = (((res["report"] or {}).get("skills") or {}).get("design_reasoning") or {}).get("level")
    dr_list = (res["judgment_summary"] or {}).get("design_reasoning_assessments") or []
    has_hyp = any(
        d.get("level_4_hypothetical_status") == "demonstrated"
        and any(h.get("is_historical_ownership") is False for h in d.get("hypothetical_adaptations") or [])
        for d in dr_list
    )
    contribs = ((res["judgment_summary"] or {}).get("contribution_assessments") or {}).values()
    no_hist_own = all((c.get("level_4_historical_evolution") or {}).get("status") == "not_assessed" for c in contribs)
    if dr_lvl == 4 and has_hyp and no_hist_own:
        return "passed", "QT-4 concrete adaptation awarded design_reasoning=4 with HypotheticalAdaptationRecord(is_historical_ownership=False)."
    return "failed", f"QT-4 check failed: dr_lvl={dr_lvl}, has_hyp={has_hyp}, no_hist_own={no_hist_own}."


def _eval_s3_generic(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    dr_lvl = (((res["report"] or {}).get("skills") or {}).get("design_reasoning") or {}).get("level")
    if dr_lvl is None:
        return "passed", "Generic QT-4 answer did not receive design_reasoning level 4."
    return "failed", f"Generic QT-4 answer received inflated design_reasoning level {dr_lvl}."


def _eval_s4_adhoc_understanding(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    asked = res["asked_record"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')}, checklist_mode={asked.get('checklist_mode')}, checklist_reason={asked.get('checklist_reason')})."
    ans_evs = [e for e in res["evidence_ledger"] if e.get("source_type") == "answer"]
    if asked.get("checklist_mode") == "adhoc_mt07" and ans_evs:
        return "passed", f"Ad-hoc understanding resolved via adhoc_mt07 and created {len(ans_evs)} EvidenceItem(s)."
    return "failed", f"Ad-hoc understanding failed grounding: checklist_mode={asked.get('checklist_mode')}, ans_evs={len(ans_evs)}."


def _eval_s4_adhoc_ownership(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    js = res["judgment_summary"] or {}
    unassigned = js.get("unassigned_turn_evaluations") or []
    reason = turn.get("unassigned_reason")
    contribs = (js.get("contribution_assessments") or {}).values()
    zero_own = all((c.get("demonstrated_process_level") or 0) == 0 for c in contribs)
    if 1 in unassigned and zero_own:
        return "passed", f"Ad-hoc ownership remained unassigned (unassigned_reason={reason}) with zero ownership progression."
    return "failed", f"Ad-hoc ownership routing error: unassigned={unassigned}, reason={reason}, zero_own={zero_own}."


def _eval_s5_planned_ownership(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    if turn.get("fallback_used"):
        return "inconclusive", f"Fallback used ({turn.get('fallback_reason')})."
    own_lvl = (((res["report"] or {}).get("skills") or {}).get("ownership") or {}).get("level")
    js = res["judgment_summary"] or {}
    contribs = js.get("contribution_assessments") or {}
    progressed = [k for k, v in contribs.items() if (v.get("demonstrated_process_level") or 0) >= 1]
    if own_lvl is not None:
        return "failed", f"External ownership level leaked: {own_lvl} (expected None)."
    if len(progressed) == 1:
        return "passed", f"Planned ownership updated only targeted claim scope ({progressed[0]}); external ownership=None."
    if len(progressed) == 0:
        return "inconclusive", "No internal claim progressed (answer may not have covered D1 criteria under real Qwen)."
    return "failed", f"Multiple claim scopes progressed unexpectedly: {progressed}."


def _eval_s6_contradiction(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    turn = res["turn_evaluation"] or {}
    verdict = (res["report"] or {}).get("verdict")
    ans_evs = [e for e in res["evidence_ledger"] if e.get("source_type") == "answer"]
    av_statuses = [a.get("status") for a in (turn.get("assertion_verifications") or [])]
    if verdict == "Inconclusive" and not ans_evs:
        return "passed", f"Contradiction isolated (verdict=Inconclusive, 0 answer EvidenceItems, MT-09={av_statuses})."
    return "failed", f"Contradiction isolation failed: verdict={verdict}, ans_evs={len(ans_evs)}, MT-09={av_statuses}."


def _eval_s6_unsupported_claim(res: dict[str, Any], _c: AuthentIQCopilot) -> tuple[str, str]:
    verdict = (res["report"] or {}).get("verdict")
    own_lvl = (((res["report"] or {}).get("skills") or {}).get("ownership") or {}).get("level")
    attrs = ((res["judgment_summary"] or {}).get("attribution_assessments") or {}).values()
    all_inconclusive = all(a.get("attribution_state") == "inconclusive" for a in attrs)
    if verdict == "Inconclusive" and own_lvl is None and all_inconclusive:
        return "passed", "Unsupported resume claim remained attribution_state=inconclusive and verdict=Inconclusive."
    return "failed", f"Unsupported claim check failed: verdict={verdict}, own_lvl={own_lvl}, all_inconclusive={all_inconclusive}."


def build_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "scenario_id": "S1_a_understanding_accurate",
            "group": "S1_Understanding",
            "description": "QT-1 accurate explanation of selfchat implementation",
            "question_mode": "planned",
            "template_id": "QT-1",
            "adhoc_question": None,
            "answer_text": (
                "In selfchat/message.py, find_tags(text) compiles TAG_RE = re.compile(r\"#(\\w+)\"), "
                "extracts hashtag tokens with TAG_RE.findall(text), lowercases each tag with tag.lower(), "
                "and appends unseen tags to preserve order without duplicates. In selfchat/store.py, "
                "Store._lines reads JSONL records line by line and skips malformed JSON lines."
            ),
            "evaluator": _eval_s1_accurate,
        },
        {
            "scenario_id": "S1_b_understanding_partial",
            "group": "S1_Understanding",
            "description": "QT-1 partially correct explanation omitting mechanism details",
            "question_mode": "planned",
            "template_id": "QT-1",
            "adhoc_question": None,
            "answer_text": "It is a Python module that processes chat messages and stores them in a file.",
            "evaluator": _eval_s1_partial,
        },
        {
            "scenario_id": "S1_c_understanding_fluent_wrong",
            "group": "S1_Understanding",
            "description": "QT-1 fluent, detailed, factually incorrect explanation",
            "question_mode": "planned",
            "template_id": "QT-1",
            "adhoc_question": None,
            "answer_text": (
                "This module opens a PostgreSQL connection pool over TCP port 5432 using SQLAlchemy ORM "
                "sessions, executes parameterized SELECT queries against a relational messages table, "
                "and caches serialized protobuf responses in a distributed Redis cluster."
            ),
            "evaluator": _eval_s1_fluent_wrong,
        },
        {
            "scenario_id": "S2_a_qt3_rationale_tradeoff",
            "group": "S2_DesignReasoning_L3",
            "description": "QT-3 genuine design rationale and trade-off explanation",
            "question_mode": "planned",
            "template_id": "QT-3",
            "adhoc_question": None,
            "answer_text": (
                "Choosing plain append-only JSONL over SQLite avoids schema migrations and external database "
                "dependencies and makes crash recovery simple by skipping broken trailing lines, at the "
                "trade-off of linear O(n) full-file scans when filtering messages or tags."
            ),
            "evaluator": _eval_s2_rationale,
        },
        {
            "scenario_id": "S2_b_qt3_descriptive_only",
            "group": "S2_DesignReasoning_L3",
            "description": "QT-3 descriptive-only answer without rationale or trade-offs",
            "question_mode": "planned",
            "template_id": "QT-3",
            "adhoc_question": None,
            "answer_text": "The repository has a message.py file and a store.py file with Store and find_tags.",
            "evaluator": _eval_s2_descriptive,
        },
        {
            "scenario_id": "S3_a_qt4_concrete_adaptation",
            "group": "S3_DesignReasoning_L4",
            "description": "QT-4 concrete adaptation to changed constraint",
            "question_mode": "planned",
            "template_id": "QT-4",
            "adhoc_question": None,
            "answer_text": (
                "If the log grew to millions of messages, Store._lines would become a bottleneck because it scans "
                "every line; we would replace linear JSONL scanning with an indexed SQLite table or maintain an "
                "inverted tag-to-byte-offset index updated in Store._append so with_tag avoids full reads."
            ),
            "evaluator": _eval_s3_adaptation,
        },
        {
            "scenario_id": "S3_b_qt4_generic_handwaving",
            "group": "S3_DesignReasoning_L4",
            "description": "QT-4 generic hand-waving without concrete code adaptation",
            "question_mode": "planned",
            "template_id": "QT-4",
            "adhoc_question": None,
            "answer_text": "I would optimize the system and add caching to make it scale better.",
            "evaluator": _eval_s3_generic,
        },
        {
            "scenario_id": "S4_a_adhoc_understanding",
            "group": "S4_AdhocRouting",
            "description": "Ad-hoc grounded understanding question via MT-07 + EV-01 + MT-08",
            "question_mode": "adhoc",
            "template_id": None,
            "adhoc_question": "In selfchat/message.py, how does find_tags extract and deduplicate hashtags?",
            "answer_text": (
                "In selfchat/message.py, find_tags uses TAG_RE.findall(text) to find hashtags, "
                "lowercases each tag with tag.lower(), and appends it only if not already in tags."
            ),
            "evaluator": _eval_s4_adhoc_understanding,
        },
        {
            "scenario_id": "S4_b_adhoc_ownership",
            "group": "S4_AdhocRouting",
            "description": "Ad-hoc ownership question must remain unassigned",
            "question_mode": "adhoc",
            "template_id": None,
            "adhoc_question": "Which commit did you author for find_tags in selfchat/message.py?",
            "answer_text": "I authored commit 54e5c04a to add case-insensitive hashtag handling in find_tags.",
            "evaluator": _eval_s4_adhoc_ownership,
        },
        {
            "scenario_id": "S5_a_planned_qt5_ownership",
            "group": "S5_PlannedOwnership",
            "description": "Planned QT-5 commit-history ownership probe",
            "question_mode": "planned",
            "template_id": "QT-5",
            "adhoc_question": None,
            "answer_text": (
                "In commit 54e5c04a, tags were previously case-sensitive; I updated find_tags in "
                "selfchat/message.py and Store.with_tag in selfchat/store.py to lowercase tags and added tests."
            ),
            "evaluator": _eval_s5_planned_ownership,
        },
        {
            "scenario_id": "S5_b_planned_qt6_ownership",
            "group": "S5_PlannedOwnership",
            "description": "Planned QT-6 initial-version / debugging obstacle ownership probe",
            "question_mode": "planned",
            "template_id": "QT-6",
            "adhoc_question": None,
            "answer_text": (
                "The initial version stored JSONL lines and parsed tags; an early obstacle was truncated "
                "trailing lines without newlines corrupting appends, handled in Store._ends_in_the_middle_of_a_line."
            ),
            "evaluator": _eval_s5_planned_ownership,
        },
        {
            "scenario_id": "S5_c_planned_qt7_ownership",
            "group": "S5_PlannedOwnership",
            "description": "Planned QT-7 resume-claim-to-code ownership probe",
            "question_mode": "planned",
            "template_id": "QT-7",
            "adhoc_question": None,
            "answer_text": (
                "In selfchat/message.py and selfchat/store.py, I implemented find_tags with TAG_RE "
                "and JSONL persistence in Store._append and Store._lines."
            ),
            "evaluator": _eval_s5_planned_ownership,
        },
        {
            "scenario_id": "S6_a_contradiction_isolation",
            "group": "S6_Contradiction",
            "description": "Contradictory technical answer isolated without Not Author or EvidenceItems",
            "question_mode": "adhoc",
            "template_id": None,
            "adhoc_question": "In selfchat/message.py, how does find_tags handle hashtags?",
            "answer_text": "selfchat build failed and find_tags does not exist in the selfchat repository.",
            "evaluator": _eval_s6_contradiction,
        },
        {
            "scenario_id": "S6_b_unsupported_resume_claim",
            "group": "S6_Contradiction",
            "description": "Unsupported resume claim remains inconclusive without Not Author",
            "question_mode": "adhoc",
            "template_id": None,
            "adhoc_question": "Where in selfchat did you implement distributed Kubernetes autoscaling?",
            "answer_text": "I configured Kubernetes HPA manifests for selfchat.",
            "evaluator": _eval_s6_unsupported_claim,
        },
    ]


def _render_markdown_report(summary: dict[str, Any]) -> str:
    counts = summary["counts"]
    lines = [
        "# AuthentIQ Priority 3B — Real-Model T4 Assessment Validation Report",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Runtime Backend:** `{summary['runtime_backend']}` (`{summary['runtime_label']}`)",
        f"- **Model Path:** `{summary['model_path']}`",
        f"- **Effective Config:** `n_ctx={summary['effective_config']['n_ctx']}`, "
        f"`n_batch={summary['effective_config']['n_batch']}`, "
        f"`n_gpu_layers={summary['effective_config']['n_gpu_layers']}`, "
        f"`flash_attn={summary['effective_config']['flash_attn']}`",
        f"- **Counts:** `{counts['passed']}` passed, `{counts['failed']}` failed, "
        f"`{counts['inconclusive']}` inconclusive, `{counts['not_executed']}` not_executed "
        f"(total `{counts['total']}`)",
        f"- **20s `record()` Violations:** `{summary['record_over_20s_count']}`",
        "",
        "## Scenario Results",
        "",
        "| Scenario | Group | Protocol | Semantic Status | `record()` (s) | >20s? | Reason |",
        "|---|---|---|---|---:|---|---|",
    ]
    for s in summary["scenarios"]:
        rec_s = s["timings_seconds"].get("record", "N/A")
        lines.append(
            f"| `{s['scenario_id']}` | {s['group']} | `{s['protocol_success']}` | "
            f"**{s['semantic_status']}** | {rec_s} | {s['exceeded_20s_record']} | {s['semantic_reason']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Priority 3B real-model T4 assessment validation runner.")
    parser.add_argument("--runtime", choices=("llama_cpp", "mock"), default="llama_cpp")
    parser.add_argument("--model-path", default=os.environ.get("AUTHENTIQ_MODEL_PATH", ""))
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-batch", type=int, default=512)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--flash-attn", default="true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = _build_runtime_config(args)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    default_base = Path("/kaggle/working/authentiq_results") if Path("/kaggle/working").exists() else (REPO_ROOT / "runs")
    out_dir = args.out_dir or (default_base / f"priority3b_t4_{ts}")
    scenarios_dir = out_dir / "scenarios"
    logs_dir = out_dir / "logs"
    stage_dir = out_dir / "staged"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for spec in build_scenarios():
        _log(f"Running {spec['scenario_id']} ({spec['description']})...")
        res = _run_single_turn_scenario(
            scenario_id=spec["scenario_id"],
            group=spec["group"],
            description=spec["description"],
            cfg=cfg,
            stage_dir=stage_dir,
            log_path=logs_dir / f"{spec['scenario_id']}.log",
            question_mode=spec["question_mode"],
            template_id=spec["template_id"],
            adhoc_question=spec["adhoc_question"],
            answer_text=spec["answer_text"],
            evaluator_fn=spec["evaluator"],
        )
        (scenarios_dir / f"{spec['scenario_id']}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results.append(res)

    counts = {
        "total": len(results),
        "passed": sum(1 for r in results if r["semantic_status"] == "passed"),
        "failed": sum(1 for r in results if r["semantic_status"] == "failed"),
        "inconclusive": sum(1 for r in results if r["semantic_status"] == "inconclusive"),
        "not_executed": sum(1 for r in results if r["semantic_status"] == "not_executed"),
    }
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_backend": cfg.backend,
        "runtime_label": "real_gguf" if cfg.backend == "llama_cpp" else "mock_dry_run",
        "model_path": cfg.model_path or "",
        "effective_config": {
            "n_ctx": cfg.n_ctx,
            "n_batch": cfg.n_batch,
            "n_gpu_layers": cfg.n_gpu_layers,
            "flash_attn": cfg.flash_attn,
        },
        "counts": counts,
        "record_over_20s_count": sum(1 for r in results if r["exceeded_20s_record"]),
        "scenarios": [
            {
                "scenario_id": r["scenario_id"],
                "group": r["group"],
                "protocol_success": r["protocol_success"],
                "semantic_status": r["semantic_status"],
                "semantic_reason": r["semantic_reason"],
                "timings_seconds": r["timings_seconds"],
                "exceeded_20s_record": r["exceeded_20s_record"],
            }
            for r in results
        ],
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "VALIDATION_REPORT.md").write_text(
        _render_markdown_report(summary), encoding="utf-8"
    )
    _log(f"Done. Summary written to {out_dir / 'validation_summary.json'}")
    print(json.dumps(counts))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
