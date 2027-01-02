# 04 — Local Model and Hardware Strategy

> **Historical Planning Document (Pre-Implementation Archive):** Written prior to T4 execution (`§8` was left empty at planning time). For completed real Tesla T4 benchmarks (`Qwen2.5-7B-Instruct Q4_K_M`), see [doc/benchmarks.md](../benchmarks.md) and [doc/validation/PRIORITY_2_VALIDATION.md](../validation/PRIORITY_2_VALIDATION.md).

Tags are defined in [`00_MASTER_OVERVIEW.md`](00_MASTER_OVERVIEW.md). Requirement IDs are in [`02_REQUIREMENTS_AND_CONSTRAINTS.md`](02_REQUIREMENTS_AND_CONSTRAINTS.md). Source legend is in [`03_RESEARCH_PLAN_AND_READING_LIST.md`](03_RESEARCH_PLAN_AND_READING_LIST.md) §0.

**Status: no model, runtime, or submission form is chosen yet (`D-M1`–`D-M7` remain `Open`).** Measured results in Section 9 remain empty until executed on target T4 hardware.

## 1. T4 hardware facts and official runtime limits

| Fact | Value | Source |
|---|---|---|
| Evaluation machine | 1 NVIDIA T4 GPU (16 GB VRAM), 30 GB RAM (Colab free has ~12 GB RAM) | PDF p.8; `README.md` (`[OFFICIAL]`) |
| Memory / bandwidth | 16 GB GDDR6, up to 320 GB/s (one datasheet states 300 GB/s) | NVIDIA datasheet `[P]` |
| FP16 tensor peak / CUDA / Tensor cores | 65 TFLOPS / 2,560 / 320 | NVIDIA `[P]` |
| Compute capability | `sm_75` (Turing) | vLLM docs `[P]` |
| `bfloat16` / `FP8 W8A8` | Not supported on Turing; use `float16` / INT4 or INT8 quantisation | vLLM docs `[P]`; FlashAttention README `[P]` |

**Derived decode ceiling [INFERENCE, arithmetic, not measured]:** `320 GB/s` divided by active weight bytes per token gives theoretical upper bounds of ~128 tok/s (2.5 GB), ~56 tok/s (5.7 GB), and ~34 tok/s (9.3 GB). Real engines achieve a fraction of this ceiling.

## 2. Official limits vs internal engineering targets

| Method / Phase | Official limit (`limits.py`, `PROTOCOL.md`) | Clock starts (`systems.py`, `REFERENCE.md`) | Internal target `[PROPOSED]` |
|---|---|---|---|
| `start` | `600 s` per candidate | **At process/container launch** in stdio/Docker (`--class` includes import/init; notebook excludes setup cells & `__init__`) | `<= 300 s` |
| `rank` | `600 s` (standalone fresh object/process/container) | **At process/container launch** in stdio/Docker | Seconds (0 LLM calls via `D-013`) |
| `suggest`, `asked`, `record`, `notes`, `report` | `20 s` per call | Request write to reply line (stdio) or method call (`ClassSystem`) | `P95 <= 10 s` |
| Process exit after `report` / `rank` | `10 s` after stdin closes | When stdin closes | `< 1 s` |

**[VERIFIED-KIT] Critical starter-kit implications:**
1. **Model loading counts toward `start()` (and `rank()`) in Docker/`--cmd` mode:** Because `ProcessSystem` starts `self._launched = time.monotonic()` when spawning the container/process and measures `start` from `self._launched`, loading a model at startup directly consumes the 600 s `start` budget.
2. **Zero-LLM `rank()` (`D-013`) eliminates `rank` load risk:** Because `rank` runs in a brand-new container/process (`start` is not called first), loading a model just for `rank` would waste launch time and VRAM unnecessarily.
3. **Efficiency scoring (`p.6`, `REFERENCE.md`):** The harness records `latency.json` (`start_seconds`, per-method `mean_seconds` / `max_seconds`, `violations`). Peak RAM (`resource.getrusage`) and peak VRAM (`nvidia-smi` / `torch.cuda.max_memory_allocated()`) are **not** measured by the harness and must be measured and reported by us (`DEL-2`).
4. **Short outputs:** Under a 10 s internal target, model calls must emit short bounded JSON (no long chain-of-thought or unbounded thinking tokens).

### JSON-lines runtime configuration

The normal JSON-lines entry point reads these environment variables once when
it creates `AuthentIQCopilot`:

| Variable | Meaning | Default when unset |
|---|---|---|
| `AUTHENTIQ_RUNTIME_BACKEND` | `mock` or `llama_cpp` | `mock` (development default) |
| `AUTHENTIQ_MODEL_PATH` | Local GGUF file path for `llama_cpp` | No path; real runtime startup fails |
| `AUTHENTIQ_N_CTX` | llama.cpp context token count, integer >= 256 | Unset; llama-cpp-python 0.3.38 uses its 512-token default |
| `AUTHENTIQ_N_GPU_LAYERS` | Layers requested for GPU offload, integer >= -1 (`-1` means all) | `-1` |
| `AUTHENTIQ_N_THREADS` | CPU thread count, integer >= 1 | Unset; library default |
| `AUTHENTIQ_N_BATCH` | Prompt-processing batch size, integer >= 1 | Unset; library default |
| `AUTHENTIQ_FLASH_ATTN` | Boolean: `true/false`, `yes/no`, `on/off`, or `1/0` | Unset; library default |

Integer variables accept signed decimal integer strings; invalid syntax or
values outside the `RuntimeConfig` bounds fail during configuration. Boolean
spelling is case-insensitive. These values do not trigger a CPU/mock fallback.
The server does not print the model path or tuning values. An explicit real
deployment should set `AUTHENTIQ_N_CTX` after measuring representative prompt
sizes and memory use; there is no universally optimal fixed context. Context
preflight checks tokenizer-counted prompt tokens plus each task's full output
budget against the effective model context and returns a marked deterministic
fallback on overflow. It does not accept that fallback as verified evaluation
provenance.

The table documents configuration defaults, not validated T4 tuning. The
512-token library default is insufficient for tasks whose output budget is 512
tokens plus prompt tokens, so leaving context unset in real mode can cause
context-overflow fallbacks.

**KV cache check [INFERENCE]:**

| Model | Layers storing KV | KV heads | Head dim | KV per token (fp16) | KV at 16K context |
|---|---|---|---|---|---|
| Qwen3.5 9B (hybrid) | 8 of 32 | 4 | 256 | 32 KiB | 0.5 GiB |
| Qwen3 8B (dense) `[M, verify config.json]` | 36 | 8 | 128 | 144 KiB | 2.25 GiB |

## 3. Runtime candidates (undecided)

| Runtime | T4 (`sm_75`) evidence | Quantisation | Structured output | Determinism & packaging notes | Status |
|---|---|---|---|---|---|
| `llama.cpp` (`llama-cpp-python` or `llama-server`) | Built for `sm_75`; flash attention reported working on Turing `[S]` | GGUF (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`) | GBNF grammars & JSON-Schema subset `[P]` | Single-sequence deterministic decoding to test (`E-03`). Prebuilt tarballs risk CPU fallback if CUDA missing `[S]`; `llama-server` loopback under `--network none` must be tested (`OQ-14`); in-process bindings avoid loopback | **Primary hypothesis** |
| `vLLM` | AWQ, GPTQ, INT8, GGUF, bitsandbytes listed for Turing; Marlin/FP8 unsupported (v0.9 docs `[P]`); Gemma 4 hit shared-mem issue on Turing `[S]` | AWQ, GPTQ, FP16 | Built-in guided decoding `[M]` | Heavy image size and startup compilation cost eat into Docker `start` launch clock | **Challenger (`E-06`)** |
| `transformers` + `bitsandbytes`/`AWQ` | Supported on Turing `[P]` | 4/8-bit | Library wrappers | Slower eager decode `[W]` | **Reference only** |
| `Ollama` | Wrapper over `llama.cpp` `[S]` | GGUF | Passes through | Extra daemon, harder pinning, higher RAM | Rejected |

**Docker stdio & git rules (`PROTOCOL.md`, `Dockerfile`):**
- All model/runtime logs must go to `stderr` (`stdout` contamination causes immediate protocol failure, exit code `2`).
- Dependencies and model weights must be pinned (`pip install pkg==x.y.z`, base image pinned by tag + SHA256 digest, model file verified by SHA256) and baked into the Docker image (or downloaded in notebook setup cells).

## 4. Model candidates (undecided)

Selection rule **[PROPOSED]**: choose the **smallest** model passing quality and false-accusation gates (`E-05`), starting with one model (no separate embedding/reranker model unless retrieval fails `E-05`/`E-08`).

| Candidate | Approx. size (4-bit) | Architecture notes | T4 considerations | Evidence quality |
|---|---|---|---|---|
| Qwen3 4B / 8B / 14B | ~2.5 / 5 / 9.3 GB | Dense, Apache 2.0 `[W]`, hybrid thinking mode (must disable/cap) | Mature kernels; 14B reduces decode speed headroom | `[W]`/`[S]` — verify model cards |
| Qwen3.5 4B / 9B | 9B Q4_K_M ~5.7 GB | Hybrid Gated DeltaNet + full attention `[S]` | Verify `llama.cpp` `sm_75` support & thinking mode overhead (`E-07`) | `[S]`/`[W]` |
| Gemma 4 E2B / E4B | Small dense | Apache 2.0 `[S]` | Works in `llama.cpp` on T4 `[S]`; vLLM had Turing issues `[S]` | `[S]` |
| Llama 3.x 3B / 8B | ~2 / 5 GB | Standard dense | Mature kernels | `[W]` |
| Phi-4 family (3.8B / 5.6B / 14B) | ~2.5–9 GB | MIT `[S]` | 14B heavy for Efficiency score | `[S]` |

*(Verify exact licences, `"2507"` variants, and `config.json` dimensions on Hugging Face before benchmarking.)*

## 5. Structured-output & determinism plan [PROPOSED]

- **Flat model schemas:** Keep `llm_gateway` task schemas flat (enums, bounded strings, bounded arrays) because `llama.cpp` JSON-Schema decoding supports a subset (`03` §7). Validate externally with Pydantic; re-derive any quotes by substring search; fall back to `"unclear"` / `fallback_used` on truncation or validation error.
- **Determinism (`TRU-7`, `harness repro`):** Single sequence at a time, greedy decoding (`temperature=0`, `top_k=1`), fixed seed, fixed thread count, prompt-cache behaviour verified in `E-03` (cached vs uncached prefix).

## 6. Submission form trade-offs (`D-M7`, undecided)

| Form | Pros | Cons / Risks |
|---|---|---|
| **Docker** (`Dockerfile` at repo root) | Full control of CUDA + pinned `llama.cpp` build; `30 GB RAM` evaluation machine; local parity with `--network none` | Image size with baked weights (`OQ-12`); `start` timer includes container launch + model load |
| **Kaggle notebook** | `16 GB VRAM` + `30 GB RAM`; easy T4 access | Setup cells download/build at pinned versions (`OQ-15`); setup not timed by `harness`, but `__init__` runs before `run(MyCopilot())` |
| **Google Colab notebook** | Fast iteration | ~12 GB system RAM ceiling (`CON-2`, `README.md`) — risky for 8B/9B models + parsing |

## 7. Experiments (none executed yet)

| ID | Priority | What | Metrics | Proposed gate |
|---|---|---|---|---|
| E-01 | Must | Build pinned runtime for `sm_75` in target env; run offline (`--network none`); verify clean stdout (`MinimalCopilot` + model) | Build time, image size, load success, clean stdout | Runs offline, zero non-protocol stdout |
| E-02 | Must | Latency & memory matrix across shortlisted models × quants (`Q4_K_M`, `Q5_K_M`, `Q6_K`) | Cold/warm load time, prefill tok/s (1K–8K), decode tok/s, peak VRAM (`nvidia-smi` / NVML), peak RSS (`resource.getrusage`), >= 5 runs | Fits `start <= 300s` & call `<= 10s` with margin |
| E-03 | Must | Determinism: 100 prompts × 20 runs + restarts + cached vs uncached prefix; also verify via `python3 -m harness repro` | Bitwise-identical share | 100% identical on same build/machine |
| E-04 | Must | Structured output on 200 synthetic prompts: single-pass vs rationale-first vs two-step | Schema validity, truncation rate, enum accuracy, added latency | ~100% valid JSON, truncation detected |
| E-05 | Must | Task quality probe on independently labelled set + reference check | Agreement with labels, false-contradiction rate | Choose smallest passing false-accusation gate |
| E-06 | Should | `vLLM` challenger on T4 (`sm_75`) | Startup time, single-stream tok/s, VRAM, guided decoding, determinism (3 h time-box) | Abort on kernel error |
| E-07 | Should | Qwen3.5 on `llama.cpp` vs FP16 Transformers reference (20 prompts, thinking off) | Token agreement, tok/s, VRAM | Within measured tolerance |
| E-08 | Should | Context cap sweep (`n_ctx` vs prefill latency & recall) | Latency vs `n_ctx` | Sets per-call context cap |
| E-09 | Should | Injection smoke test (30 payloads in README & candidate answers) | Label flip rate | Zero verdict-relevant flips |
| E-10 | Should | Paired-fairness test (same facts, varied fluency/length/imperfect English) | Label change rate | Zero verdict-relevant flips |
| E-11 | Should | End-to-end `start()` + full interview via `harness run` on all 6 sample candidates | `latency.json` breakdown, peak RAM, peak VRAM | `start <= 300s`, others `P95 <= 10s` |
| E-12 | Could | Peak RAM across full pipeline on large repo | Peak RSS, VRAM | Only needed if targeting 12 GB Colab |

## 8. Results (empty until measured)

| Candidate (model, quant, runtime, build) | Load s | Prefill tok/s (1K / 4K) | Decode tok/s | Peak VRAM | Peak RAM | Determinism | JSON validity | Task agreement |
|---|---|---|---|---|---|---|---|---|
| *None run yet* | — | — | — | — | — | — | — | — |

## 9. Decision status

`D-M1` (Runtime), `D-M2` (Model family/size), `D-M3` (Quantisation), `D-M4` (Single vs multi-model), `D-M5` (Output constraint method), `D-M6` (Determinism config), and `D-M7` (Submission form) all remain **`Open`** until `E-01`–`E-05` measurements are collected (`07_DECISION_RECORDS.md` §3).
