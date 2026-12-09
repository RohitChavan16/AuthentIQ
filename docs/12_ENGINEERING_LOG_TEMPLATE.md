# 12 — Engineering Log Template

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Copy this template to `docs/engineering_log.md` (or `doc/engineering_log.md` per `OQ-10`) at the start of implementation and record actual runs only. Rules:

- **Real entries only.** Never fabricate results or mark a test passing without a run record.
- **Record failures & reversals.** They directly feed the *"where it still fails"* section of `SOLUTION.md`.
- **Not `SOLUTION.md`.** This log is AI-assisted engineering documentation; `SOLUTION.md` must be written by the candidate alone (`DOC-1`).
- **Append-only** using IDs `L-0001`, `L-0002`, ...

## 1. Daily entry
```text
## Day N — summary
Done:
Blocked:
Next:
Decisions made today (IDs):
Experiments run today (IDs):
Defects found today (IDs):
Cuts or scope changes (reason):
Human notes for SOLUTION.md (own words):
```

## 2. Decision entry
```text
### L-0000 Decision — title
Date/Day:
Record: D-xxx (new / changed / approved)
Problem:
Chosen:
Alternatives considered and why rejected:
Evidence (experiment IDs, measurements):
Approved by (human / pending):
```

## 3. Experiment entry
```text
### L-0000 Experiment E-xx — title
Hypothesis:
Pinned versions (runtime commit, model file + SHA256, pip packages, CUDA/driver, Python):
Environment (GPU, RAM, submission form, --network none yes/no):
Inputs (files, prompts, count):
Procedure:
Runs: n =
Raw results (table or saved path):
Analysis:
Decision or follow-up:
Caveats:
```

## 4. Benchmark & latency table (`DEL-2`)

Fill strictly from `latency.json`, `resource.getrusage`, and `nvidia-smi` / `torch.cuda.max_memory_allocated()`.

| Run ID | Candidate & build | Mode (`class`/`docker`) | `start_seconds` | `suggest` mean / max | `record` mean / max | Peak RAM | Peak VRAM | Exit code (`validation.json`) |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

Before/after optimisation log:

| Change | Metric | Before (`n`, spread) | After (`n`, spread) | Same inputs? | `harness repro` still exit 0? |
|---|---|---|---|---|---|
| | | | | | |

## 5. Failure and incident entry
```text
### L-0000 Failure — title
What happened:
Where (module, method, harness exit code / stderr.log):
Evidence (log excerpt, file):
Cause (known / suspected / unknown):
Fix or workaround:
Regression test added (path):
Still open? (yes / no)
```

## 6. Limitations and issues found

| ID | Description | Severity | Impact | Evidence | Status | Fix idea |
|---|---|---|---|---|---|---|
| | | | | | | |

## 7. Heuristic calibration log (`TRU-6`)
```text
Heuristic: H-xx
Raw signal:
Candidate thresholds tried:
Dev data used (IDs):
Result per threshold (counts):
Chosen threshold & justification:
False-accusation effect:
Calibrated: yes / no (if no, source stays "provisional")
```

## 8. Test & harness run record
```text
Run ID:
Command (e.g. pytest / python3 -m harness run|repro|rank|check):
Commit:
Cases run / passed / failed (problems, warnings):
Output saved at (run folder / validation.json / repro.json):
```

## 9. Change request (architecture)
```text
Problem found:
Evidence:
Alternative proposed:
Trade-offs:
Record updated: D-xxx
Human decision: approve / reject / defer
```

## 10. Remaining open questions tracker (`02` §5)

*(Note: `OQ-1`–`OQ-9`, `OQ-16`, `OQ-18` are resolved by `starter-kit/` reconciliation; track remaining items below.)*

| ID | Question | Where it matters | Answer and source | Date answered |
|---|---|---|---|---|
| OQ-10 | `doc/` vs `docs/` folder name | Submission compliance | | |
| OQ-11 | Single vs dual T4 on Kaggle | Memory budget | | |
| OQ-12 | Docker image size / build limits | Packaging | | |
| OQ-13 | Nature of `ai_only` judge | Attack / style testing | | |
| OQ-14 | Loopback inside `--network none` | `llama-server` vs bindings (`E-01`) | | |
| OQ-15 | Notebook setup-cell time/session limits | Kaggle/Colab packaging | | |
| OQ-17 | Manipulation penalty vs neutral | Trust scoring (`D-017`) | | |
