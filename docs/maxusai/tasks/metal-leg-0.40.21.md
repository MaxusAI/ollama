# TASK: the Metal leg of v0.40.21 (Apple Silicon, mlx-metal and metal)

Claimed by the Metal host (`macbook-pro-m5-max-128GB/mlx-metal`) on 2026-12-05, at the maintainer's word. Status:
**claimed, not started.** No GPU step has run.

The fold (#523, branch `task/upstream-sync-0.40.21`) merged upstream v0.40.21 at `163369cb0`. Its pins are llama.cpp
b12973, MLX `6a4891e5` and MLX-C `a26f2d58`. Apple Silicon still serves `0.40.16-dynres-0-gd50a283` (llama.cpp
b12177, MLX `54a70511`, MLX-C `57731b00`). **It skipped v0.40.19**, so this leg gates v0.40.19 and v0.40.21 together.
That includes #517's port of the fork's MLX runner onto upstream's batch scheduler, which has never run on Metal.

## Scope

- **One leg for two folds.** It writes no `-0-40-19` Metal profiles: Apple Silicon never serves b12734 or MLX
  `fc344c98`. The v0.40.13 leg set the same precedent when it skipped v0.40.5.
- **Not repeated here:** the merge, 903's CUDA and hipcc gates, and the CUDA image. Those belong to the CUDA and ROCm
  hosts.
- **Only Metal can do these:**
  - the native macOS build at the new pins;
  - the MLX Go tests against a real libmlx;
  - the `mlx-metal-0-40-21` and `metal-0-40-21` profiles;
  - the runner port on Metal, including the automatic slot count (since v0.40.19, `OLLAMA_NUM_PARALLEL` defaults to
    0, and only on Metal does MLX then pick up to 8 slots from free memory);
  - Molmo 3, which upstream supports on Apple silicon only;
  - Qwen4 on MLX (below).
- **Run-local profiles until the profiles are committed.** The fold's builds stamp `0.40.19-dynres-N`, which no Metal
  profile claims. Preflight runs against a run-local copy of `expectations.toml` that admits the interim stamp, as
  the v0.40.16 leg did.

## Gates

| # | gate | power |
|---|---|---|
| 1 | Metal toolchain probe (`__METAL_VERSION__`), disk (194 GiB free; the two Qwen4 tags need 67.9 GiB), pinned python | — |
| 2 | native build at the fold head in a detached worktree (`CLEAN_DEPS=1`), payload proof | — |
| 3 | `go test ./mlx/... ./mlxrunner/... -p 1`, `OLLAMA_VISION_E2E=1`: the ported runner's first real-libmlx run on Metal | any |
| 4 | an APFS clone of production's store; a rollback check to the outgoing build | any |
| 5 | ladders for `mlx-metal-0-40-21` and `metal-0-40-21` | any |
| 6 | preflight `--quality` on both; the deploy smoke; #517's runner checks (two-pass format cells, the `num_ctx` ladder and truncation, `draft_num_predict`, a forced OOM) | any |
| 7 | slots: the stage with `OLLAMA_NUM_PARALLEL` unset (automatic) and at 1. Record the slot count MLX picks, and whether the plist should name one, because production's plist sets none | any |
| 8 | gemma4 on MLX after #20054 (11149476d): the goldens, the ladders and 004's budget fill, against ADR 0008 | any |
| 9 | the think-off A/B: seven cells plus OCRBench v1 rows 0–199. A is production's `0.40.16-dynres-0-gd50a283`, B is the fold; same clone, same suite tree, same power mode | low or high, one per pair |
| 10 | Molmo 3 on MLX: load, and one grounding request | any |
| 11 | Qwen4 checks Q1–Q8 (below) | any |
| 12 | deploy: the maintainer's call, after the tag | — |

Think-on is the maintainer's call, as it was for v0.40.13 and v0.40.16.

## Qwen4 on Metal

v0.40.21 serves Qwen4-35B-A3B on MLX through `mlxrunner/model/qwen4_exp`, **text only**: it registers no vision
module. On the GGUF path, llama.cpp runs the vision tower as Qwen3-VL's. Upstream reports four open bugs in that MLX
code, all on Apple silicon.

**Models.** Both tags are pulled only with the maintainer's OK, into the clone store:

| tag | engine | registry manifest (read 2026-12-05) |
|---|---|---|
| `qwen4:35b-a3b-nvfp4` | MLX | 1,477 layers, 33.43 GiB |
| `qwen4:35b-a3b-q4_K_M` | llama.cpp (Metal) | 4 layers, 34.44 GiB, projector included |

If the registry refuses the fold's interim stamp (the model requires 0.40.21), pull with a Go-only build of
upstream's `v0.40.21` tag made here. That needs no binary download.

| check | what | probe | pass |
|---|---|---|---|
| Q1, load and admission | [ollama#20177](https://github.com/ollama/ollama/issues/20177): the client's load check counts the 128 host-backed PLE shard layers (10.7 GiB) that `ple_host.go` maps from disk and keeps off the device | load the nvfp4 tag at the default context; read the client's required figure, the scheduler's admission price (#276), and MLX's active memory after load | loads on 128 GiB; the overcount is recorded |
| Q2, QSA past `indexer_budget` | [ollama#20173](https://github.com/ollama/ollama/issues/20173): Apple's Metal compiler aborts building `indexed_block_attention_mma` once an attention step has 6+ query rows past 2,048 tokens (M2, macOS 26.1) | prompts of ~2,100 and ~8,000 tokens, think off; a long answer with MTP drafting that crosses 2,048 tokens of context; each with slots automatic and at 1 | HTTP 200 and `done_reason` as requested; no runner restart; a `speculative decode stats` line in the drafted case; no new `MTLCompilerService` report in `~/Library/Logs/DiagnosticReports` |
| Q3, PLE row ID | [ollama#20175](https://github.com/ollama/ollama/issues/20175): one panic in the PLE lookup, `Qwen PLE row ID -1081590231 outside [0,160003584)`. That number is the bit pattern of the float32 −1.064, while the hashes are int64 and cannot go negative, so the lead is a buffer read after reuse, not a hash overflow. A fix is being proposed separately | a soak: mixed prompt lengths and prefix-cache hits and near-misses, `qwen3.6:35b-a3b-nvfp4` loaded beside it (`OLLAMA_MAX_LOADED_MODELS=2`), slots automatic, `OLLAMA_DEBUG=1`; then the fix's own test | zero `Qwen PLE row ID` panics over the soak. A reproduction is a finding, and nothing goes upstream until it is replicated and fixed |
| Q4, prefix-cache growth | [ollama#19891](https://github.com/ollama/ollama/issues/19891): snapshots paged out but never evicted, about 0.6 GiB per distinct prompt. v0.40.21's d0e848237 now keeps restore points unless memory is short | 15 distinct ~10,000-token prompts that diverge at token 2, `OLLAMA_DEBUG=2`; record the `/api/ps` size, trie `paged_out` and the snapshot count per prompt | recorded. Growth with no eviction is a finding for the deploy decision |
| Q5, config spelling | [ml-explore/mlx-lm#2128](https://github.com/ml-explore/mlx-lm/pull/2128): transformers saves Qwen4's attention layers as `indexed_attention`; `qwen4_exp/config.go:139` accepts only `linear_attention` and `full_attention` | a unit test that loads a config with `indexed_attention` layer types | the test records today's refusal. A one-line mapping is the fix, if the maintainer wants it in the fork |
| Q6, an image on MLX | the MLX path has no vision module | an image request to `qwen4:35b-a3b-nvfp4` | a clean 4xx with a message, not a crash and not a silently dropped image. Recorded until the vision port lands (`tasks/qwen4-mlx-vision.md`) |
| Q7, an image on Metal GGUF | Qwen4 vision through llama-server on Metal; `qwen4exp` gets no image-token floor (fold record, "Qwen4 on this fork") | one image request, then the seven-cell vision suite think-off; record `prompt_eval_count` | answers; the cells are the baseline the MLX vision port must meet |
| Q8, reasoning effort | upstream #20178 (merged) advertises only Qwen4's effort levels; #20185 (open) accepts `off` | `think` true and false, and each effort level, on both engines | answers in every mode; `off` recorded as upstream leaves it |

## Results

None yet.

`macbook-pro-m5-max-128GB/mlx-metal`
