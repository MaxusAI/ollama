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

## Status (2026-12-02)

| gate | state |
|---|---|
| 1, the merge | **done**: `76fbac998`. 19 conflicted files, resolved below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` (78 packages ok). The MLX tests skip without libmlx, so they say nothing about MLX: the ported scheduler tests and `TestGenerationOutputStopAndMetrics` must run on the CUDA payload |
| 2, docs and paths | **clean**: `check_source_paths.py --changed-since 44fe6bd8e` resolves every reference |
| no-GPU harness gates | **green**: `test_verdicts.py`, `test_summarizers.py`, `test_rescore.py` (1 skipped), `test_mlx_test_gate.py`, `test_check_source_paths.py` |
| 3, the patch series | **re-cut**: `a5869c651`. 002, 004 and 801 moved onto the `mtmd-*` files; normalised for the renames, file order and indent their changed lines equal the b12177 cut. The full series applies in order to a fresh b12734 with plain `git apply`, and libmtmd and libllama build with it (CPU). **903 compile gate passes** on sm_75 and sm_120a, its mutation firing in all 10 config tables (`tasks/mmq-compile-0419.sh`). **903's guard-page gate passes on sm_75 and sm_120a** (`tasks/mmq-0419-gate.sh`): every pass is backed by a faulting control, and the ids_dst control faults in all four fused NVFP4 cases, including the two new weight-scale cases (below) |
| 4, image | building: `maxusai/ollama:sync-0.40.19-fold` at `f63beddcc`, stamp `0.40.16-dynres-7-gf63bedd` |
| 5, preflight | queued behind the build (`tasks/canary-0419.sh`, profiles `cuda-0-40-19` / `mlx-cuda-0-40-19` cloned from 0-40-13 by `tasks/exp-0419.py`) |
| 6, campaigns | queued behind the canary (`tasks/gate6-0419.sh`): think-off on three arms (fold, the v0.40.16 fold image, production), think-on on fold and production |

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

The three failing patches are about 130 changed lines of the fork's vision core, re-cut by hand (`a5869c651`):

| patch | b12177 site | b12734 site |
|---|---|---|
| 002 | `clip.cpp` loader case; `mtmd.cpp` preprocessor case (`ctx_v`) | `mtmd-model.cpp`; `mtmd.cpp` (`models.v.get()`); `models/nemotron-v2-vl.cpp` unchanged |
| 004 | `clip-model.h` field; `clip.cpp` gemma4 case; `mtmd-image.cpp` | `mtmd-model.h`; `mtmd-model.cpp`; `mtmd-image.cpp` (`clip_image_size` → `mtmd_image_size`) |
| 801 | `clip_ctx` constructor (`ctx_params.cb_eval`) | `mtmd_backends` constructor in `mtmd-subcontext.cpp` (`cb_eval`), one scheduler shared by vision and audio, as each `clip_ctx` had its own before |

- **Equivalence:** with those renames, the file order `git diff` sorts into, and 801's indent normalised, each re-cut's
  `+`/`-` lines equal the b12177 cut's.
- **Applies and builds:** the full series (001, 002, 004, 005, 801, 802, 805, 903) applies in order with plain
  `git apply` to a fresh `git archive b12734` tree, and a CPU build of libmtmd and libllama with it succeeds (001's
  hooks need the compat headers on the include path, as Ollama's CMake adds them).
- **002 still needed.** b12734 gives its own `PROJECTOR_TYPE_NEMOTRON_OMNI` a native dynamic-resolution path, but the
  compat layer maps Ollama's `nemotron_h_omni` GGUFs onto `nemotron_v2_vl` (`llama-ollama-compat.cpp`), which upstream
  still serves at a fixed 512x512. A lead for retiring 002: map onto `nemotron_omni` instead, and measure.

**903 at b12734.** The padding still feeds every `src1` allocation in `ggml_cuda_mul_mat_q`, now including
0d69255c5's fused NVFP4 weight scale without gate/up (the fusion args carry the scale, `gate` is null).
- **Compile gate** (`tasks/mmq-compile-0419.sh`, GPU-free, CUDA 13.0): sm_75 and sm_120a compile clean; the
  mutation fails both builds on the static_assert in all 10 tables, still every `mmq-config-*.cuh` b12734 has
  (CDNA1's stream-k-free config, 6970118ef, sits in `mmq-config-cdna.cuh`).
- **Guard-page gate** (`tasks/mmq-0419-gate.sh`, `mmq-rules-gpu-0419.sh`, `mmq-variant-0419.py`): v0.40.16's, with
  PREC re-anchored (upstream keys the fused src1 precision on `fusion`, not `gate`), the fused op's new name
  (`MUL_MAT_FUSION`), and two sm_120 cases for the fused weight scale (`fs_nvfp4_id150` and its W4A8 twin). All
  six variant builds (three variants, stock and debug) pass the script's own checks on the tree.

**903's guard-page gate on b12734** (`tasks/mmq-0419-gate.sh`, run by one driver on 2026-12-02: sm_75 on GPU1, RTX
2080 Ti, 07:48-08:24; sm_120a on GPU0 08:24-09:12; results `tasks/mmq-successor-results/gate-0419-sm75.tsv` and
`gate-0419-sm120.tsv`). The variants are v0.40.16's: `pr462` (the branch), `pr462jb` (src1 padded by J_best blocks)
and `pr462ids0` (no ids_dst padding).

| case | pr462, all modes | jb control, guard:src1 | ids0 control, guard:ids_dst |
|---|---|---|---|
| dense321 (sm_75) | pass | **faults 3/3** | n/a (no ids_dst) |
| ids16 (both) | pass | **faults 3/3** | **faults 3/3** |
| j100_b0 (sm_120a) | pass | **faults 3/3** | **faults 3/3** |
| j100_b1 (sm_120a) | pass | **faults 3/3** | **faults 3/3** |
| fu_dense17 (both) | pass | passes | n/a (no ids_dst) |
| fu_id17b (both) | pass | passes | **faults 3/3** |
| fu_id2048 (both) | pass | passes | **faults 3/3** |
| fu_nvfp4_id150 (sm_120a) | pass | passes | **faults 3/3** |
| fu_nvfp4_w4a8_id150 (sm_120a) | pass | passes | **faults 3/3** |
| fs_nvfp4_id150 (sm_120a, new) | pass | passes | **faults 3/3** |
| fs_nvfp4_w4a8_id150 (sm_120a, new) | pass | passes | **faults 3/3** |

- **`pr462` passes in every case on both GPUs:** 3/3 under the src1 guard, 3/3 under the ids_dst guard and 3/3 on
  the stock pool, plus 1/1 at exact allocation with 0 memcheck errors. That is 20 case-mode rows on sm_75 and 40 on
  sm_120a. No GPU process was left behind.
- **Evidence for src1:** dense321, ids16 and the j100 cases. **Evidence for ids_dst:** every MUL_MAT_ID case,
  including both new weight-scale cases, so 0d69255c5's path does reach the MMQ allocation 903 pads.
- The fused src1 rows are not evidence, because their control passes too. At v0.40.16 the fused NVFP4 src1 control
  faulted 1/3; here it passes 3/3, so it is no evidence either way.
- The `MMQ_FUSED` debug print confirms that every `fu_` case (three on sm_75, five on sm_120a) reaches the fused MMQ
  kernel, and that ids16 and the j100 cases do not. It prints `gate != nullptr`, so it reads 0 for the two `fs_`
  cases by construction; their ids_dst faults are what show they reach MMQ.
- The gate's summary tables label the first column with v0.40.13's tree name (b11351). That label is a carried
  string: each run's start line records the tree it actually ran (`6c4139189` on `52f6e0247`).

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
- **903**: compile, mutation and guard-page gates at b12734 (all three done, above).
- **qwen2.5vl**: the fp16 overflow repro, for 2cbfc3cf3 and 08f49598c.

## Build stamp

`scripts/env.sh` stamps builds with `git describe --tags --first-parent`. After this merge that returned
`v0.40.19-1486-g...`: describe stops at 10 candidate tags, and the merge brings in more than ten upstream tags
(v0.40.17-rc0 to v0.40.19), so upstream's won over the fork's nearer `v0.40.16-dynres` (found with
`--candidates=50`). Every preflight version pattern would have rejected the image. `f63beddcc` makes `env.sh` and
`build_darwin.sh` describe with `--match 'v*-dynres*'` first and fall back to any tag; the stamp is now
`0.40.16-dynres-N-g<sha>`, the convention the canary expects.

## Lost cells

v0.40.16's gate-6 cells (`t0416*`, `l0416*`) and v0.40.13's (`t0413*`, `l0413*`) lived in scratch worktrees that a
clean-up removed; the vision suite's `scores_*.json` are gitignored. Only the summaries in the two fold records
remain. So gate 6 re-runs its controls, adds the v0.40.16 fold image as an arm, and copies every cell to
`preflight-runs/gate6-0419-files` at the end. The GPU-fit helper the gates sourced (`gpu-fit-0350.sh`) was lost the
same way. Its replacement is host tooling, so it lives beside the results on the host's durable disk, not in this
public fork; `canary-0419.sh` and `gate6-0419.sh` source it from `$GPU_FIT`.

## gfx1151 (`amd-server`, 2026-12-02)

**The setup.**
- Image: `maxusai-ollama:0.40.16-dynres-7-gf63bedd-rocm7-gfx1151`, built with `Dockerfile.rocm` on
  `rocm/dev-ubuntu-24.04:7.2.4-complete` at `f63beddcc`. The later commits are docs and gate scripts.
- llama-server: commit `52f6e0247`.
- The canary ran in production's environment: f16 KV, flash attention on, two-pass, and two slots
  (`OLLAMA_NUM_PARALLEL=2`, set explicitly as production sets it). It served a hard-linked clone of production's
  store.
- gfx1151 serves GGUF through llama-server, so the MLX runner port does not run here.

**The results.**
- **Gate 3, 903 under hipcc at b12734.**
  - It compiles with no errors.
  - The padding mutation fails on the guard's `static_assert` in all ten tables, which include the six AMD tables
    (`rdna3_5` among them). There are no syntax errors.
  - Restored, it compiles.
- **Two re-cuts, one behaviour.** The ROCm host re-cut 002, 004 and 801 in parallel (#515, closed as superseded).
  Applied to a fresh b12734, the two series' trees differ in two places:
  - 004's duplicate `PAD_NONE` assignment, which upstream `7bd180830` already makes in the same branch;
  - 801's explicit `#include <string>`.

  Neither difference changes behaviour.
- **Gate 4.** Compared with the image that carried #515's series under the v0.40.16 Go, 50 of 51 native libraries
  are byte-identical. `libmtmd` differs, because of those two lines. 801's marker is in `libmtmd`.
- **Gate 5, `rocm7-0-40-19`.**
  - All 24 ladder values and the three prefixes are byte-identical to `rocm7-0-40-16`'s.
  - Preflight `--quality` passes with PASS=27 SKIP=5 (`runs/preflight-rocm7-0419-canary-gf63bedd.json`).
  - 801 works when its variable is set and is inert when it is unset. Unset, it logs nothing over the preflight
    run. With `OLLAMA_CLIP_NODE_STATS=inp_pos`, one nemotron3 image logs `inp_pos`: ADD, f32, n=6144000, max_abs
    29.1, 0 non-finite values.
- **Gate 6, think-off on four models.** The table compares the fold's Go with the v0.40.16 Go on the same b12734
  payload, and the whole fold with v0.40.16.

| model | the Go merge alone (`r0419c_` → `r0419a_`) | the whole fold, against v0.40.16 (`r0416a_` → `r0419a_`): fold : v0.40.16 : neutral |
|---|---|---|
| nemotron3 | 0 of 1012 cells differ | 76 cells differ; 24 : 20 : 10 |
| gemma4:26b-a4b | 0 of 1007 | 38; 2 : 2 : 1 |
| gemma4:31b | 0 of 1013 | 36; 4 : 0 : 1 |
| qwen3.8 | 0 of 1004 | 40; 6 : 4 : 5 |

- **The Go merge moves no think-off cell here.** Every score is byte-identical.
- **All of the fold's movement on gfx1151 comes from the payload (b12177 → b12734).** It is the movement #515 measured:
  - nemotron3's `bbox_contract` writes `ref_Size` for `ref_size`, a one-token change, so the scorer reads the
    declaration as invalid;
  - nemotron3's free-frame `bbox_2d` nesting;
  - qwen3.8's `multi_3img` q4 boxes in the pixel frame: b12177's boxes, scaled;
  - gemma4 dialect flips, which this time went the fold's way (31b `bbox_contract_pinned`, IoU 0.04 → 0.85).
- **Every model finishes all 27 cases** with `stop` and valid JSON.
- **The qwen3.8 cell count.** qwen3.8 compares 1004 cells, not 1005. Its `multi_3img` q4 box comes back in the pixel
  frame, so the scorer records no `q4_bbox_space` field for it.
- **Think-on.** The cells (`r0419on_`) are compared with v0.40.16's (`r0416on_`). Both arms use the #477
  protocol: a ladder from 8192 to 65536, with a cold server for each model and rung, in production's environment.

| model | sampling | cells that differ | quality: fold : v0.40.16 : neutral | not converged: v0.40.16 → fold |
|---|---|---|---|---|
| nemotron3 | sampled (no card), so read it as a rate | 198 of 1016 | 23 : 41 : 29 | 0 → 0 |
| gemma4:31b | greedy (card) | 63 of 1012 | 0 : 2 : 0 | 0 → 0 |
| qwen3.8 | sampled (no card) | 118 of 1007 | 14 : 17 : 13 | 0 → 0 |
| gemma4:26b-a4b | greedy (card) | 120 of 1010 | 2 : 1 : 0 | **1 → 0** |

- **The loop gate passes.** gemma4:26b's `multi_3img_anchored` did not converge at 65536 on v0.40.16. On the fold it
  finishes: three tests are capped at 16384, one at 32768, and all finish by 65536. No model leaves a test
  unconverged.
- **gemma4's quality moves are single greedy cells.**
  - 26b: `scene_single_pinned` hits 1 → 6 and IoU 0.04 → 0.98; `scene_single_anchored` IoU 0.97 → 0.79.
  - 31b: two IoU drifts of −0.005.
- **The sampled models are draws.** nemotron3's earlier fold-to-fold think-on rows were 18 : 56 (v0.40.5),
  45 : 29 (v0.40.13) and 39 : 30 (v0.40.16), so 23 : 41 lies inside that spread. qwen3.8's 14 : 17 is v0.40.16's
  14 : 16. In two free-frame cases (`bboxm_free_*`), qwen3.8 now declares and answers in pixel coordinates. Its
  declared IoU holds there.

## Open

- Run the MLX tests on the CUDA payload (they skip in the Go container).
- The CUDA host still serves v0.40.13-dynres; this fold would take it to v0.40.19 directly.
