# TASK: fold upstream v0.40.19

Upstream [v0.40.19](https://github.com/ollama/ollama/releases/tag/v0.40.19) (2026-11-26) folds onto `main` at
`44fe6bd8e`: the v0.40.16-dynres tag (`d50a283a7`), #511, and the gfx1151 and Apple Silicon deploy docs (#513, #514).
- **Size:** v0.40.16..v0.40.19 is 37 commits, 310 files, +30,937/−3,427. It takes v0.40.17 and v0.40.18 on the way.
- **Where:** branch `task/upstream-sync-0.40.19`, on the CUDA host (`ai-server/mlx-cuda`).
- **Why the tag and not v0.40.20:** v0.40.20 is at rc0 (2026-11-28), one commit on v0.40.19: a llama-server bump to
  b12816. It can follow as a small fold once it is final.
- **What upstream brings:**
  - models: Inkling 2 Mini (Apple silicon only in this release);
  - MLX serves several requests at once (ab9295d03), with prefixes shared across request slots (b8db8d5b5), batched
    speculative verification (db5266a71), saved history adapted to memory pressure (73ee71ddc) and a default
    parallelism chosen from free memory (0b243a141, Metal only);
  - shared tensor helpers and model setup across MLX architectures (318ee284a);
  - `OLLAMA_NUM_PARALLEL` now defaults to 0, "the backend default" (below);
  - changing the context-shift setting no longer reloads the model (42ac2c0c1); Vulkan iGPUs use mmap and Windows
    iGPUs skip pinned host memory (3f3fa58f7, 15af2b261); tool schemas keep keywords Ollama does not model
    (a5864fcb3); disabled thinking maps to the model's lowest level (563261918);
  - `ollama launch` and app work, which the server does not use.

## Status (2026-12-01)

| gate | state |
|---|---|
| 1, the merge | **done**: `76fbac998`. 19 conflicted files, resolved below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` (78 packages ok). The MLX tests skip without libmlx, so they say nothing about MLX: the ported scheduler tests and `TestGenerationOutputStopAndMetrics` must run on the CUDA payload |
| 2, docs and paths | **clean**: `check_source_paths.py --changed-since 44fe6bd8e` resolves every reference |
| no-GPU harness gates | **green**: `test_verdicts.py`, `test_summarizers.py`, `test_rescore.py` (1 skipped), `test_mlx_test_gate.py`, `test_check_source_paths.py` |
| 3, the patch series | **open**: 001 (upstream's), 005, 802, 805 and 903 apply to a fresh b12734; **002, 004 and 801 do not** (below) |
| 4, image | not built |
| 5, preflight | not run |
| 6, campaigns | not run |

## Native inputs

| input | v0.40.16 fold | v0.40.19 |
|---|---|---|
| `LLAMA_CPP_VERSION` | b12177 | **b12734** (`52f6e0247`; b12257 at v0.40.17, b12651 at v0.40.18) |
| `MLX_VERSION` | `54a70511` | **`fc344c98`** (v0.40.17) |
| `MLX_C_VERSION` | `57731b00` | **`a26f2d58`** (v0.40.17) |

- **llama.cpp b12177..b12734** is 557 commits: 41 in `tools/mtmd`, 69 in `ggml-cuda` (9 flash-attention, 13 MMQ).
  Those that touch what the fork serves:
  - **7d7f02875, `clip.cpp`, `clip.h` and `clip-model.h` are gone**, consolidated into `mtmd-*` files. The renames:
    `clip_model_loader` → `mtmd_model_loader` (`mtmd-model.cpp`), `clip_hparams` → `mtmd_hparams`
    (`mtmd-model.h`), `clip_graph_*` → `mtmd_graph_*`, `clip_ctx` → most likely `mtmd_subcontext`
    (`mtmd-subcontext.h`). This is what breaks 002, 004 and 801.
  - 08f49598c, the Qwen-VL projectors require a 2x2 spatial merge: diff the projector cases of every served model.
  - 2cbfc3cf3, SKU-aware FP16/BF16 accumulation precision on NVIDIA: the class of the qwen2.5vl fp16 overflow.
  - 9 flash-attention commits (239242322 compact bias, 054a1babf K/V read order, 77e2db8ca and 9d7b2d739 new
    configs, 5c008e000 Inkling 2): gemma4's loop gate runs again.
  - 13 MMQ commits, among them b94959a64 (duplicate expert ids): the code 903 guards.
  - 20c2e9665 gemma4 audio input, and Inkling 2 support.

## Gate 3: the patch series at b12734

Plain `git apply`, in order, on a fresh b12734 checkout:

| patch | at b12734 |
|---|---|
| 001 hooks (upstream's) | applies; upstream re-cut it against `mtmd-model.cpp` |
| 002 nemotron dynres | **fails**: `clip.cpp` (gone) and `mtmd.cpp` (`struct mtmd_context` context moved); its `models/nemotron-v2-vl.cpp` hunk applies |
| 004 gemma4 budget fill | **fails**: `clip-model.h` and `clip.cpp` (gone) and both `mtmd-image.cpp` hunks |
| 005 pinned overshoot | applies |
| 801 clip node meter | **fails**: `clip.cpp` (gone) |
| 802 LM node meter, 805 FA force-tile, 903 MMQ padding guard | apply |

The three failing patches are about 130 changed lines of the fork's vision core. They need a hand re-cut onto the
renamed files. 903 applying is not enough: its compile and guard-page gates run again at b12734.

## The merge

`git merge v0.40.19` onto `44fe6bd8e`: 16 content conflicts and 3 modify/delete.

**The MLX runner is a port, not a hunk pick.** Upstream's concurrent generation replaces the serial
`TextGenerationPipeline` with a batch scheduler (`scheduler.go`, `prefillCursor`, `generationOutput`). Upstream has
none of the following, so each fork feature moved into the new structure:

| fork feature | where it lives now |
|---|---|
| stop sequences (the two-pass marker stop) | `generationOutput.consume`; a held stop prefix is flushed before `finish()` in `batchScheduler.finish` |
| intermediate metrics (two-pass) | `generationOutput.stampMetrics`, on every chunk |
| report a panic, then stop (`fatalRunnerError`) | a recover in `runBatchRequests`, after `skipCleanupOnPanic`: `reportFatal` hands the error to every admitted caller (one second per slow reader), closes its stream, and the scheduler returns the error, which stops `Run` (the fork's `srv.Shutdown` kept) |
| explicit `num_ctx` enforced (ADR 0050) | `--ctx-size` sets `numCtx` and upstream's `parallelContext`; both sides pass it only for an explicit `num_ctx` |
| `promptWindow.fit`, vision prefill budget (ADR 0014), image min/max tokens | `Prepare`, which merged cleanly |
| chunk zero covers every bidirectional image (ADR 0014) | `growOpeningChunk(pos, n, limit)` after both prefill branches (plan and chunked); `requestMedia.inputLen` is gone upstream |
| restore floor for bidirectional media (ADR 0014) | `beginAt`, on top of upstream's `insideAtomicItem`, and on upstream's cross-slot peer reuse: a peer below the floor is skipped, and a peer restore that aligns below it frees to zero |
| `draft_num_predict` | `capped()` on both reads of upstream's per-session depth controller |
| idle `memory peak=… held=…` log | `batchScheduler.logMemory`, after the idle cache clear |

**Other resolutions:**
- `gemma4embedding` (3 files, plus upstream's new `batch_test.go`): stays deleted, as decided at the v0.40.2 fold
  (`upstream-sync-0.40.2.md`).
- `envconfig/config.go`: `OLLAMA_FORMAT_TWO_PASS` kept, with upstream's `OLLAMA_NUM_PARALLEL` text.
- `llm/llama_server.go` `appendLoadModeArgs`: upstream's loop (Vulkan mmap, Windows `--no-host`), with the fork's
  `OLLAMA_IGPU_DIRECT_IO` gate on the Linux direct-I/O branch only.
- `server/sched.go`: the reload check is upstream's `reloadReason` switch, and the fork's two MLX `num_ctx` rules
  are reasons in it. The load path keeps the fork's MLX `effectiveNumCtx` branch; `req.contextShift` is gone,
  because upstream sets it when the runner is created.
- `server/routes.go`: the fork's two-pass loops stay. Upstream's framed structured output (`FormatFrames`, Inkling
  2 only) is computed per pass from that pass's format; `thinkingClose` stays the fork's.
- `server/prompt.go`: upstream's Inkling 2 image render, with the fork's four return values.
- `mlxrunner/client.go`: the fork's struct, `NewClient` and `runnerArgs`. The JSON-schema element keeps
  `max_whitespace_cnt` inside upstream's framed sequence. `parallelContextHint` reads the atomic context field.
- `mlxrunner/model/gemma4/gemma4.go`: upstream's `root.Quantization()` (equivalent). The fork's config has no
  `UseBidirectionalAttention`, so there is no check; `Forward` keeps the fork's signatures (no mask parameter) with
  upstream's `cache.Layer`. Upstream's new `batch_test.go` (independent cache rows across batched requests) is
  adapted to those signatures, not dropped.
- `llama/compat/README.md`: upstream's `mtmd-model.cpp` line for 001; the fork's re-cut procedure stays. The
  002/004/801 descriptions change with the re-cut.
- **Tests.** `runner_recover_test.go` and the two runner tests in `unwind_test.go` drove `runRequest`, which is gone.
  They now drive `runBatchRequests` with a request whose admission panics; `TestReportFatalDeliversToAdmittedCallers`
  is new. `TestSharedPrefixMediaIdentity` (upstream's) expected a resume before a bidirectional image; under the
  fork's floor that is zero, and a causal case keeps upstream's partial reuse. `TestGenerationOutputStopAndMetrics`
  is new. The vision e2e test queues through the scheduler.

## What the gates must re-measure

- **The MLX runner port, on both MLX hosts.** Every row in the table above is new code on a new scheduler. The
  harness gates that cover it: the two-pass format cells (stop sequences, intermediate metrics), the `num_ctx`
  ladder and truncation, the gemma4 MLX vision goldens (opening chunk, restore floor), `draft_num_predict`, and a
  forced OOM (report then stop).
- **`OLLAMA_NUM_PARALLEL` defaults to 0.** On CUDA nothing changes: the llama.cpp path takes `max(n, 1)`
  (`server/sched.go`) and MLX's automatic parallelism is Metal-only (`mlxrunner/parallel.go`). **On Apple Silicon
  MLX now picks up to 8 slots from free memory** unless `OLLAMA_NUM_PARALLEL=1` is set. MLX admission prices
  weights only, so the Metal host either pins 1 or measures the new default first.
- **gemma4 GGUF vision**, after the 004 re-cut: scores and goldens, bounding boxes first.
- **gemma4 loops**: the full think-on ladder, for the flash-attention commits.
- **903**: compile, mutation and guard-page gates at b12734.
- **qwen2.5vl**: the fp16 overflow repro, for 2cbfc3cf3 and 08f49598c.

## Open

- Re-cut 002, 004 and 801 onto `mtmd-model.cpp`, `mtmd-model.h`, `mtmd-image.cpp` and `mtmd.cpp`.
- Run the MLX tests on the CUDA payload (they skip in the Go container).
- The CUDA host still serves v0.40.13-dynres; this fold would take it to v0.40.19 directly.
