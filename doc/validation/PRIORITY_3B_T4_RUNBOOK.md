# AuthentIQ Priority 3B — Real Qwen T4 Validation Runbook

**Target Commit:** `18a039c73b0ffec60ba92ed5982a2da838a050ab`  
**Runner Script:** [validate_priority3b_t4.py](file:///e:/AIML_Projects/AuthentIQ/scripts/validate_priority3b_t4.py)  
**Model:** `Qwen2.5-7B-Instruct Q4_K_M` (`llama_cpp`, `n_ctx=4096`, `n_batch=512`, `n_gpu_layers=-1`, `flash_attn=true`)

---

## 1. Kaggle T4 Execution Command

Run from the repository root inside the existing Kaggle environment without modifying production code or weakening evidence gates:

```bash
/kaggle/working/authentiq-venv/bin/python scripts/validate_priority3b_t4.py \
  --runtime llama_cpp \
  --model-path /kaggle/input/YOUR_MODEL_DATASET/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --n-ctx 4096 \
  --n-batch 512 \
  --n-gpu-layers -1 \
  --flash-attn true
```

- By default, outputs are written to a fresh timestamped directory `/kaggle/working/authentiq_results/priority3b_t4_<UTC_TIMESTAMP>/` so existing results (e.g., `/kaggle/working/authentiq_results/priority3b_t4_20270102_130044/`) are never overwritten.
- Pass `--out-dir /path/to/custom_dir` to override the output directory.

---

## 2. Output Artifacts Produced

- `validation_summary.json` — Consolidated counts (`passed`, `failed`, `inconclusive`, `not_executed`), effective runtime config, `record()` latencies, and `>20s` flags.
- `VALIDATION_REPORT.md` — Human-readable table separating protocol status (`protocol_success`) from semantic assessment outcome (`semantic_status`).
- `scenarios/<scenario_id>.json` — Complete per-scenario record including `question_asked`, `candidate_answer`, `asked_record`, `turn_evaluation` (`evaluation`, `assertion_verifications`, `fallback_used`, `fallback_reason`, `unassigned_reason`), `evidence_ledger`, `judgment_summary`, `notes`, `report`, and per-method timings.
- `logs/<scenario_id>.log` — Full `ai_interviewer` / `llm_gateway` / `EvidenceLedger` logs for each scenario.

---

## 3. Scenarios Exercised (`S1`–`S6`, 14 Sub-Cases)

- **S1 (`S1_a`–`S1_c`):** `QT-1` accurate vs. partial vs. fluent-but-wrong understanding.
- **S2 (`S2_a`–`S2_b`):** `QT-3` genuine rationale/trade-off vs. descriptive-only answer.
- **S3 (`S3_a`–`S3_b`):** `QT-4` concrete adaptation (`HypotheticalAdaptationRecord`, `is_historical_ownership=False`) vs. generic hand-waving.
- **S4 (`S4_a`–`S4_b`):** Ad-hoc grounded understanding (`adhoc_mt07`) vs. ad-hoc ownership (`interviewer_own_not_ownership_evidence`).
- **S5 (`S5_a`–`S5_c`):** Planned `QT-5`, `QT-6`, `QT-7` internal target-claim progression with external `skills.ownership.level = null`.
- **S6 (`S6_a`–`S6_b`):** Contradictory technical answer and unsupported resume claim isolation (`verdict = "Inconclusive"`).
