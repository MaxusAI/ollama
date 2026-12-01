# llama.cpp compatibility layer

This directory holds a temporary in-process compatibility layer for existing
published Ollama GGUFs whose metadata or tensor layout does not yet match what
llama.cpp expects directly. The layer translates those files in memory at load
time so users do not need to re-pull or re-create models during the transition
to llama-server.

This patch model is intended to be short lived. The target end state is that
published models and newly created models use llama.cpp-compatible metadata and
tensor layouts on disk, and this directory can be removed.

The layer is applied automatically at build time via CMake `FetchContent`'s
`PATCH_COMMAND` for normal fetched builds. If CMake is pointed at a source
override through `FETCHCONTENT_SOURCE_DIR_LLAMA_CPP`, the same patch is applied
during configure. If `OLLAMA_LLAMA_CPP_SOURCE` is set, the patch is
intentionally skipped so a developer can iterate on a local llama.cpp tree.

## Files

- `llama-ollama-compat.h`, `llama-ollama-compat.cpp` - the compatibility
  entry points and per-architecture handlers.
- `llama-ollama-compat-util.h`, `llama-ollama-compat-util.cpp` - helpers for
  KV edits, tensor renames, skip-prefix tracking, tensor load operations, and
  small tensor repacking primitives.
- `001-llama-cpp-hooks.patch` - small additive call-site edits in llama.cpp files.
  It currently touches `src/llama-model-loader.cpp` and `tools/mtmd/mtmd-model.cpp`
  (the file upstream refactored and renamed from `tools/mtmd/clip.cpp`, first
  seen at b12257, upstream #31865).

  **Re-cut for the mtmd refactor (b12734, the v0.40.19 fold).** llama.cpp
  `7d7f02875` (#31865, first in b12211) removed `clip.cpp`, `clip.h` and
  `clip-model.h` and moved their code into `mtmd-model.cpp`/`.h` (hparams and
  loading), `mtmd-graph.cpp` (graph helpers) and `mtmd-subcontext.cpp`
  (backends and scheduler); `clip_hparams` is now `mtmd_hparams` and
  `clip_image_size` is `mtmd_image_size`. The changed lines are the b12177
  cut's, moved to the new files; the notes on each patch say where.
- `002-llama-cpp-nemotron-dynres.patch` - switches the nemotron_v2_vl projector
  from a fixed 512x512 canvas (256 tokens/image) to native-aspect dynamic
  resolution (256..3328 tokens, `<img>`/`</img>` markers, interpolated position
  embeddings). Fork-carried port of llama.cpp PR #23638; see
  `docs/maxusai/nemotron-dynres-patch.md`.
  **Re-cut for b12734:** the token limits sit in `mtmd-model.cpp`'s
  NEMOTRON_V2_VL hparams branch, and the preprocessor line in `mtmd.cpp` passes
  `models.v.get()` where it passed `ctx_v`. The graph hunk in
  `models/nemotron-v2-vl.cpp` is unchanged.
- `004-llama-cpp-gemma4-budget-fill.patch` - gemma4/gemma4u reference sizing:
  scale every image (up or down) so the 48-aligned patch grid fills the token
  budget, snapped down to Gemma 4's supported ladder (70/140/280/560/1120), and
  resize directly (`PAD_NONE`) instead of letterboxing (upstream's own setting
  since `7bd180830`, b12021). Off-ladder grids
  measurably break `box_2d` vertical grounding; see
  `docs/maxusai/gemma4-bbox-investigation-findings.md`. Makes
  `--image-min-tokens` a no-op for gemma4.

  **Re-cut for b11963 (the v0.40.13 fold).** llama.cpp `f711c8f30` (#30736)
  moved the dyn_size sizing into the static
  `mtmd_image_preprocessor_dyn_size::get_target_size()`, behind a virtual
  `target_size()`, and added `image_round_half_even` next to 004's field. The
  budget-fill branch now sits in `get_target_size()`, so every caller of the
  dyn_size target size, not only `preprocess`, sees the gemma4 grid. The
  changed lines are otherwise those of the b11669 cut.

  **Re-cut for b12734 (the v0.40.19 fold).** The `image_budget_fill` field is
  in `mtmd_hparams` (`mtmd-model.h`), the opt-in in `mtmd-model.cpp`'s
  GEMMA4V/GEMMA4UV branch, and `calc_size_budget_fill` takes and returns
  `mtmd_image_size`. The patch no longer sets `image_resize_pad = PAD_NONE`:
  upstream `7bd180830` (#30922, b12021) sets it in the same branch, so the line
  had been a duplicate assignment since the v0.40.16 fold. The sizing logic is
  unchanged.

  **Upstream converging on 70/1120 is not redundancy (checked 2026-09-18, at
  b10864).** llama.cpp moved its own gemma4 defaults from
  `set_limit_image_tokens(40, 280)` to `(70, 1120)` at b10864 — exactly the
  endpoints of the ladder above — which invites the question of whether this
  patch can now go. It cannot, and the reason is that the two changes are
  orthogonal. Those bounds are inputs to `calc_size_preserved_ratio`, which
  rounds each axis to align and then clamps DOWN when over `max_pixels` or
  scales UP when under `min_pixels`; it neither snaps to the ladder nor fills
  to the budget, so an under-budget image keeps its natural rounded grid. 004
  replaces that call for gemma4 with `calc_size_budget_fill`. Upstream changed
  the bounds fed to an algorithm; this patch changes the algorithm. Two further
  checks: 004 never touches `set_limit_image_tokens` at all — that line appears
  only as patch context — and the fork passes `--image-min-tokens 70
  --image-max-tokens 1120` explicitly on every gemma4 launch, so the payload's
  own defaults never bound anything here in the first place. Re-open this
  question only if upstream adds ladder snapping or budget filling to the
  dyn_size preprocessor itself, not merely because the numbers match.

  Two related facts, so the same ground is not re-walked. The patch context
  *was* re-cut for this bump (`fb18f5c94`, "re-cut 004 for llama.cpp b10864"),
  which is why it still applies: at `2b95b4a5` its context read
  `set_limit_image_tokens(40, 280)` and on `main` it reads `(70, 1120)`.
  Separately, the gemma4 branch's `image_resize_algo = RESIZE_ALGO_BICUBIC` is
  NOT a b10864 change — b10630 already set it, so it predates the 0.33.2
  baseline. A diff of the gemma4 branch spanning b9888..b10864 shows the
  resize-algo and token-limit changes together and invites treating both as
  new; only the token limits are.

  **The MLX path does not use this patch.** The `mlx-metal` preflight profiles
  carry `patchset = []` because the compat patches do not apply to MLX at all.
  Apple Silicon gets the same geometry from `llm.BudgetFillSize`
  (`llm/llama_server.go`), a Go mirror of `calc_size_budget_fill` called from
  `mlxrunner/model/gemma4/vision.go`. The two must stay in lockstep: changing one and
  not the other silently splits GGUF and MLX onto different grids, and only the
  GGUF half is covered by this patch's tests.
- `005-llama-cpp-dynres-pinned-overshoot.patch` - shared dyn_size sizing: when
  a pinned budget (min ~= max) makes the min_pixels ceil overshoot max_pixels,
  floor just under min instead. The budget is a hard ceiling; measured
  overshoots: nemotron pinned 3328 delivered 3388, gemma4 pinned 1120
  delivered 1170 (pre-004). Affects only the infeasible pinned case.
- `801-clip-node-stats-meter.patch` - **not a compatibility shim; a diagnostic**
  (see "Number bands" below). Adds an env-gated per-node meter to the clip
  graph: with `OLLAMA_CLIP_NODE_STATS=<name substring>` (or `*`) every matching
  node's output is scanned after evaluation and its max |value|, counts above
  32k/49k/60k, and non-finite counts are logged. **Inert unless the variable is
  set** - the eval callback is not even registered otherwise, so a normal build
  and a normal run are unchanged.
  **Re-cut for b12734:** the clip scheduler is now built in
  `mtmd_backends`' constructor (`mtmd-subcontext.cpp`), so the meter registers
  there. When the variable is unset, a caller's `cb_eval` is registered exactly
  as upstream does.

- `802-lm-node-stats-meter.patch` - **the language-model twin of 801**, same
  band, same fields, so one differ reads both captures. Gated on
  `OLLAMA_LM_NODE_STATS=<name substring>` (or `*`) and **inert unless set**.
- `805-fattn-force-tile.patch` - **diagnostic, env-gated.** With
  `GGML_CUDA_FATTN_FORCE_TILE=1` the MMA_F16 flash-attention kernel is
  overridden to TILE so the two can be A/B'd on a single build; inert when
  unset, and announces once when it fires. Written because the AMD WMMA branch
  in `ggml_cuda_get_best_fattn_kernel` excludes head dims 40 and 72 and caps at
  256, which puts **both gemma4 models entirely on TILE** — the tower at 72,
  the LM at 512. Measured on gfx1151: not resolvable, the negative control
  moved further than the treatment (ADR 0041). Announcing matters here: the
  deltas were smaller than drift, so "gate broken" and "gate works and changes
  nothing" are otherwise indistinguishable.

  It exists because of the gap this very README names below, under "Diagnostics
  are only useful on both sides of a comparison": localising a change to the
  encoder *or* the language model needs a meter on both, and there was one. 801
  can say "the vision tower is identical" - it did, byte-for-byte across 1346
  nodes on ROCm 7.2.4 vs 10.0.0, while 7 of 135 scored blocks still differed -
  and then triage stopped, because nothing metered where the difference actually
  was.

  **Bounded by default, unlike 801.** An LM graph carries thousands of nodes and
  is rebuilt every decode step, so an unbounded meter would write gigabytes and
  perturb the timings it is meant to explain. Only the first
  `OLLAMA_LM_NODE_STATS_GRAPHS` graphs are metered (default **1**, which is
  prefill). Every metered node is copied to host memory: this is a diagnostic
  switch, never something to leave set on a serving instance.

  It exists because the qwen2.5-vl fp16-accumulate fault
  (`docs/maxusai/qwen25vl-3b-poison-image-garbage-decode.md`, upstream
  ollama/ollama#18070) is invisible from the product surface: the observable is
  garbled text, the cause is a handful of elements out of millions overflowing
  at `v.blk.31.ffn_down`. Diagnosing it without an instrument degenerates into
  sampling, which cannot distinguish "no fault" from "not found yet". Run it
  under `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` to read magnitudes without
  overflowing; `max_abs / 65504` is the fp16 headroom. Calibrate against a known
  trigger before trusting any run - an uncalibrated meter fails silently rather
  than loudly. Usage and the trigger corpus:
  `docs/maxusai/vision-suite/synthetic-triggers/README.md`.

- `903-fix-mmq-ids-padding.patch` - **not a compatibility shim** (see "Number
  bands" below). **Guard-only since the v0.40.5 fold (b11669).** The pin now
  contains llama.cpp#29953 itself (`fc9ce6b9d`), so the backported padding is
  gone and 903 carries only the compile-time y-tile guard: the
  `ggml_cuda_mmq_get_nbytes_y_tile()` helper, which sizes both the shared-memory
  y tile and the src1 padding, and one `static_assert` per config table and type
  that the helper covers the kernel's y load. Upstream has no such check. The
  padding's retirement gate ("For the fork" in
  `docs/maxusai/upstream-mmq-29953-material.md`) passed on b11669 on sm_120a and
  sm_75 (`docs/maxusai/tasks/upstream-sync-0.40.5.md`, "Gate 3").
  **Re-cut for b11963 (the v0.40.13 fold).** llama.cpp `c49edf096` (#29948)
  moved the tile choice into `ggml_cuda_mmq_get_J_best()`, which reported
  `nthreads` through an out-parameter. That parameter now reports the chosen
  config's `ggml_cuda_mmq_get_nbytes_y_tile()` instead, and `src1_q8_1_padding`
  is that value. It equals upstream's `GGML_PAD(J*sizeof(block_q8_1_mmq),
  nthreads*sizeof(int))`, so the allocation is unchanged. The dense, MoE and
  fused gate/up paths all pad src1 with it. Upstream still has no guard.
  From 2026-10-13 (MaxusAI/ollama#462) to the v0.40.5 fold it was upstream's fix,
  llama.cpp#29953 as merged (`fc9ce6b9d`, 2026-10-08), backported to b11351, plus
  a compile-time y-tile guard. In `ggml/src/ggml-cuda/mmq.cu`, the tile is chosen
  once, at the launch's `prec_src1`, before allocating; `src1_q8_1` is then padded
  by that config's padded y tile (`nbytes_y_tile_best`, from
  `ggml_cuda_mmq_get_nbytes_y_tile()`) in both branches, and `ids_dst` by
  `J_best - 1`. Seven of #29953's eight hunks apply as they are; the MoE branch's
  allocation is adapted because b11351 predates #29941. The record is
  `docs/maxusai/tasks/mmq-29953-backport-b11351.md`.
  - **Why.** A tile loads `J` columns with no bound, so the last tile can read
    past the data. For MUL_MAT_ID, the last expert's last tile may hold a single
    row, at any batch size. `mul_mat_q_switch_J` rounds the batch up to `J`,
    while `get_J_max()` of the batch rounds down, so padding derived from the
    batch falls short for some shapes. Before #24127 (b9992), both branches
    padded by the widest tile.
  - **Why the *padded* tile and not `J` blocks.** The y load is
    `for (l0 = 0; l0 < J*MMQ_TILE_Y_K; l0 += nthreads) tile_y[l0+tid] = by0[l0+tid];`
    with no bound on `l`, so it copies the whole padded shared-memory y tile,
    `GGML_PAD(J*sizeof(block_q8_1_mmq), nthreads*sizeof(int))` bytes - the same
    expression `mmq_get_nbytes_shared()` uses. That exceeds `J` blocks whenever
    `nthreads*4` does not divide `J*144`: on sm_120 `J = 16` needs 21 blocks and
    `J = 112` needs 113. Only `J = 128` happens to equal `J - 1`.
  - **The fault it was written for** (2026-08-13). Under MoE broadcast,
    `ne11 == 1`, so upstream's `get_J_max(ne11)` returned 0. `src1_q8_1` then got
    no padding, and MMQ read up to a 128-column tile past it: an illegal memory
    access. It surfaces under Ollama because one value is passed as both `-b` and
    `-ub`, so a whole image arrives in a single ubatch.
  - **History.** Until 2026-10-05, 903 padded `get_J_max(ne12*n_expert_used)`,
    the line of llama.cpp#27044.
    - Upstream merged #29941 (`get_J_max(ne12)`, `dd266785c`) instead. That line
      is still short below 128 tokens: master aborts on a test case.
    - #27044's line was short with one expert per token, and padded no `ids_dst`.
    - The maintainer switched 903 to the widest-tile rule on 2026-10-05. The
      measurements are in `docs/maxusai/upstream-mmq-successor-material.md`.
    - **Amended the same day** to the widest *padded* tile, after llama.cpp#29953
      (the fixup to #29941) was reproduced and the requirement turned out to be
      larger than `J - 1`. The plain widest-tile rule was short by up to 5 blocks
      in 25,384 gfx1151 shapes (**q2_K only**, non-fallback, where `J = 80` with
      `nthreads = 256` needs 85 blocks against the widest tile's 80), which
      matters because the ROCm host serves gfx1151.
    - **Confirmed on gfx1151 hardware**, MaxusAI/ollama#449: hipcc's tables are
      byte-identical to nvcc's, and under a guard page the widest-tile form
      aborts while the amended form passes. Of the 25,384 counted shapes, 2,648
      can reach MMQ on that device and 2,616 have a routing that reads past the
      allocation - q2_K on RDNA3 only takes MMQ with >= 64 experts or <= 128
      tokens. `test_mul_mat_id` cannot produce the gap, because its routing is
      uniform and `J = 80` needs about 65 rows per expert; the ROCm host built
      the routing by hand. Measurements:
      `docs/maxusai/upstream-mmq-29953-material.md`.
    - **Replaced on 2026-10-13** by #29953 plus the guard (MaxusAI/ollama#462),
      verified on sm_120a and sm_75 (nvcc 12.8) and gfx1151 (hipcc, ROCm 7.2.1).
      The widest-padded-tile rule and its helper, `ggml_cuda_mmq_get_J_pad()`,
      are gone. The two entries below describe that rule, as it shipped from
      2026-10-05 to 2026-10-13.
  - **What the 2026-10-05 amendment cost.** Across five architectures and ten quantization
    types, the two rules differ in exactly one combination: gfx1151,
    non-fallback, q2_K, where `J_pad` goes from 80 to 85 blocks - **720 bytes**
    more per call. Everywhere else both give 128 blocks, so the amendment is
    free. The patch floors `nbytes_pad_y / sizeof(block_q8_1_mmq)`, which is
    sufficient because `floor(T/B) >= ceil(T/B) - 1`, the requirement.
    `docs/maxusai/tasks/mmq-jpad-cost.cu` prints the comparison;
    `tasks/mmq-successor-results/jpad-cost.txt` is its output.
  - **The guard.** One helper, `ggml_cuda_mmq_get_nbytes_y_tile()` in
    `mmq.cuh`, sizes both the shared-memory y tile and the src1 padding. A
    compile-time guard at the end of `mmq.cu` checks it against the y load
    loop's extent for every config of all ten config tables: one explicitly
    instantiated `static_assert` per (table, type), the ROCm host's variant
    (MaxusAI/ollama#458). The guard states the requirement from the kernel's
    load loop, not from the padding helpers.
    - **What fails the build:** a change that shrinks the y-tile padding, or a
      config that outgrows it. It fails on every architecture at once, with no
      GPU. Verified for #462: shrinking the helper to `J` blocks fails with 220
      errors, all from the guard, across all ten tables, on nvcc and on hipcc;
      on hipcc a one-table mutation fails with one error naming only that table.
    - **HIP needs `__HIP_DEVICE_COMPILE__`.** `vendors/hip.h` defines
      `__CUDA_ARCH__` in every HIP pass, so testing `__CUDA_ARCH__` there
      compiles the guard out silently. The first draft did exactly that and
      passed both mutations.
    - **Limits:** it cannot see the call sites, so the allocations must keep
      using the helper.
    - **Behaviour:** the retirement gate in
      `docs/maxusai/upstream-mmq-29953-material.md` ("For the fork") passes
      wherever its control faults, on sm_120a and sm_75 and on gfx1151 (117/117,
      78 of them under guard pages), and #449's hand-routed gfx1151 shapes pass
      96/96, 48 of them under a guard page, including the q2_K case the
      widest-tile rule was 5 blocks short on.
  - **At the next pin move.** From the first llama.cpp pin that contains
    #29953 (`fc9ce6b9d`), the backported hunks are upstream's own: drop them.
    - **Keep the guard** unless upstream has taken one: re-cut 903 as
      guard-only, the helper plus its `static_assert`s, so that a later upstream
      change that shrinks the padding fails the build here.
      `docs/maxusai/tasks/mmq-29953-y-tile-guard.patch` is that form (#458).
    - Check the series on a checkout before building.
  - **References.**
    - `docs/maxusai/qwen35moe-mmq-investigation.md`: the original diagnosis.
    - `docs/maxusai/mmq-padding-regression-window.md`: the affected build range.
      b9990 is the last clean build and b9992 the first defective one, so this
      must not be backported to a lineage pinned at or below b9990. There is
      nothing to fix there, and the patch will not apply.
    - `docs/maxusai/upstream-mmq-ids-padding-issue.md`: the upstream report.
- `908-revert-fattn-mma-gemma4-tiling.patch` - **retired 2026-11-04**, after
  `v0.40.13-dynres` (the last tag that carries it), on the maintainer's word.
  It reverted the device half of llama.cpp `ce8caa6e6` ("CUDA: tune FA for
  Gemma 4 on Ampere or newer", in b11081): the MMA configuration entries and
  `mma_tile_sizes` for head dimensions 256 and 512 in
  `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, back to b10969's, because the retuned
  tiling left gemma4:26b-a4b think-on in more never-converging loops on CUDA
  (b11081: 6 of 27 against 1). Its retirement gate is met at b11963: the pin's
  own tiling loops no more often than 908's (3 against 3), and think-off no
  longer favours 908 (the v0.40.13 fold record, "908's loop-rate gate on
  b11963"). The history is in `docs/maxusai/retirement-register.md`.

  **908 did reach gfx1151's code.** The file also compiles for HIP, and at
  b11963 a gfx1151 build without 908 differs from the tag's in
  `libggml-hip.so` only: 184 device functions, every one an MMA flash-attention
  kernel (`flash_attn_ext_f16`, head dimensions 64 to 576). The TILE and vec
  kernels and all other device code are byte-identical. No model this fork
  serves dispatches them on gfx1151: think-off with and without 908 is
  byte-identical on nemotron3, qwen3.8, gemma4:31b and gemma4:26b-a4b (4,035
  cells, 2026-11-04). The retirement changes CUDA builds only.
- `compat.cmake` - CMake glue, included by `llama/server/CMakeLists.txt` (and
  `cmake/local.cmake`) before `FetchContent_Declare(llama_cpp ...)`. It sets
  `OLLAMA_LLAMA_CPP_COMPAT_PATCH_COMMAND`, which FetchContent runs as its
  `PATCH_COMMAND`: the shared idempotent applier `cmake/apply-git-patches.cmake`
  with `PATCH_DIR` pointing at this directory. The applier globs `*.patch`
  here **recursively** (so `models/` too), applies them in sorted filename
  order — the numeric prefix is the apply order — skips any patch that already
  applies in reverse (`git apply --reverse --check`, which is what makes
  re-configuring and rebuilding safe), and fails the configure (`FATAL_ERROR`)
  on the first patch that does not apply. `compat.cmake` also exports
  `OLLAMA_LLAMA_CPP_COMPAT_DIR` and `OLLAMA_LLAMA_CPP_COMPAT_SOURCES` so the
  main CMakeLists can `target_sources()` the four compat source files onto the
  fetched llama.cpp targets after `FetchContent_MakeAvailable` — the sources
  are never copied into the fetched tree.
- `models/` - the sibling **new-architecture** layer: implementations of
  architectures llama.cpp doesn't support yet, each added via a small
  registration patch. (Those files *add* archs; the files above *translate*
  existing GGUFs onto archs llama.cpp already has.)

The compatibility source files stay in this directory and are linked into the
fetched llama.cpp targets. The patch file only adds call sites.

### Number bands

`cmake/apply-git-patches.cmake` globs `*.patch` recursively and applies them
in sorted filename order, so the numeric prefix is the apply order. Three bands share
that sequence and they mean different things:

- **0xx — the compatibility layer.** Translating existing published Ollama
  GGUFs onto what llama.cpp already expects, plus the `models/` patches that
  register architectures llama.cpp does not have yet. These leave when the
  published models do.
- **8xx — diagnostics and instrumentation.** Env-gated observation code that
  is inert in a normal build and run: nothing is registered and no behaviour
  changes unless the operator sets the variable. They exist because some faults
  are not observable from the product surface, and they stay as long as the
  subsystem is worth being able to inspect. Unlike 0xx and 9xx they are not
  waiting on anything, so they are **not** expected to leave.
- **9xx — fork-carried fixes for defects in stock llama.cpp/ggml.** Not
  compatibility work: upstream-reportable bugs we are carrying until upstream
  takes the fix. They sort last so they apply on top of the compat layer, and
  they leave when the pinned `LLAMA_CPP_VERSION` moves past the fix.

The distinction matters when a patch fails to apply after a llama.cpp bump. A
0xx failure means the insertion point moved and the patch needs regenerating. An
8xx failure means the same — regenerate against the new anchor; the diagnostic
is not tracking an upstream fix. A 9xx failure often means upstream fixed the
defect, and the right response is to **delete the patch**, not re-cut it —
check before regenerating.

## Load-Time Hooks

The layer runs at a small set of loader hook points:

1. Main model constructor: `translate_metadata` inspects the parsed metadata
   and mutates the in-memory `gguf_context` and `ggml_context` when a handler
   recognizes an existing published model format. It can also request mmap
   disablement when a handler needs writable backend buffers for transformed
   tensor data.
2. Main model tensor indexing: `should_skip_tensor` hides embedded projector,
   vision, audio, MTP, or other tensors that the text loader should not claim.
3. Main model tensor reads: `maybe_load_text_tensor` applies registered
   text-side load operations, such as FFN concat or dtype promotion, before
   the normal llama.cpp file read. This is wired into full model loading
   (`load_all_data`) and single-tensor reads used by tools such as
   `llama-quantize`. Since llama.cpp b10729 replaced the whole-tensor
   `load_data_for` read with slabs via `load_data_range`, the quantize-style
   slab path goes through `maybe_load_text_tensor_range`, which materializes
   the op's full output for one active tensor at a time (single-slot cache —
   evicted when the next tensor's first range arrives) and serves each
   requested (offset, size) range from it, so quantize memory stays at one
   op tensor, matching the whole-tensor `load_data_for` read it replaced.
4. `mtmd/mtmd-model` loader constructor: `translate_clip_metadata` rewrites a clip-facing
   view of monolithic GGUFs into the mmproj form expected by llama.cpp.
5. `mtmd/mtmd-model` tensor load loop: `maybe_load_tensor` applies clip-side load
   operations, such as F16 to F32 promotion, QKV merge, tensor repack, tensor
   split, or zero-fill.

Files that do not match a supported published-model marker are left unchanged.
Setting `OLLAMA_LLAMA_CPP_COMPAT=0` disables the hook bodies for internal
create-time validation and for models that are already known to be
llama.cpp-compatible on disk.

## Supported Transformations

This table tracks the dispatch surface. Keep it brief; the handler comments in
`llama-ollama-compat.cpp` are the source of truth for exact KV and tensor maps.

| Internal arch / marker | Text handling | Clip/mmproj handling |
|---|---|---|
| `gemma3` | Normalizes Gemma 3 metadata, tokenizer fields, and embedded vision/projector tensors. | Gemma 3 projector translation. |
| `gemma3` + embedding markers (`embeddinggemma`) | Maps to `gemma-embedding` metadata and fixes embedding dense/norm tensors. | n/a |
| `bert` + Snowflake markers (`snowflake-arctic-embed2`) | Fixes Snowflake Arctic Embed 2 tokenizer metadata. | n/a |
| `gemma3n` | Normalizes tokenizer/EOS metadata, truncates vocab-shaped tensors, and hides unused embedded vision/audio/projector tensors. | n/a |
| `gemma4` | Normalizes tokenizer metadata and hides embedded audio/vision/projector tensors from the text loader. | Gemma 4 vision/audio projector translation for GGUF blobs. |
| `gptoss` | Maps to `gpt-oss`, copies KVs, injects missing expert FFN metadata, and renames tensors. | n/a |
| `lfm2` | Renames norm tensors and fixes feed-forward metadata. | n/a |
| `olmo3` | Maps to the OLMo2-compatible loader path. | n/a |
| `mistral3` | Fixes RoPE/YaRN metadata and hides embedded vision/projector tensors. | Pixtral-style projector translation. |
| `qwen35`, `qwen35moe` | Fixes Qwen3.5/Qwen3-VL-style text metadata, translates embedded MTP tensors, and hides embedded vision/projector tensors. | Qwen3-VL merger-style projector translation. |
| `qwen3next` | Normalizes hybrid attention KV-head metadata and renames SSM dt tensors to the names expected by llama.cpp. | n/a |
| `qwen25vl` | Maps to `qwen2vl` metadata conventions. | Qwen2.5-VL projector translation. |
| `qwen3vl`, `qwen3vlmoe` | Adds missing Qwen3-VL metadata and hides embedded vision/projector tensors. | Qwen3-VL projector translation, including QKV merge and patch-embedding split/repack. |
| `deepseekocr` | Maps to `deepseek2-ocr`, injects missing OCR/MoE metadata, and hides embedded SAM/vision/projector tensors. | DeepSeek OCR projector translation. |
| `glmocr` | Maps GLM OCR metadata/tensors to the llama.cpp-compatible view. | GLM OCR projector translation. |
| `glm4moelite` | Maps GLM-4.7 Flash MLA metadata to the `deepseek2` path and fixes special-token metadata. | n/a |
| `laguna` | Renames legacy attention-gate tensors and SWA RoPE metadata to current llama.cpp names. | n/a |
| `nemotron_h_moe` | Fixes latent-FFN variants and hides MTP tensors. | n/a |
| `nemotron_h_omni` | Selects the Nemotron text loader and hides audio/vision/projector tensors from the text loader. | Nemotron V2 VL projector translation; audio remains disabled. |
| `llama` with Llama 3 markers | Fixes Llama 3 tokenizer metadata. | n/a |
| `llama4` | Hides embedded vision/projector tensors from the text loader. | Llama 4 projector translation. |
| `clip` projector without `clip.projector_type` | n/a | Defaults LLaVA/BakLLaVA projectors to `clip.projector_type=mlp`. |

Usage:

```sh
llama-server --model /path/to/ollama-blob --mmproj /path/to/ollama-blob
```

Passing the same monolithic GGUF as both `--model` and `--mmproj` works because
each loader applies its own translation.

Additional architectures are added by implementing a `handle_<arch>()` and,
for vision models, `handle_<arch>_clip()` in `llama-ollama-compat.cpp`, then
dispatching them from `translate_metadata` / `translate_clip_metadata`. For
monolithic vision models, also update the `compatClipArches` allowlist in
`llm/llama_server.go` so Ollama passes the main GGUF as `--mmproj`.

## Regenerating the Patch Files

After a llama.cpp bump moves the insertion points, re-apply the edits to a
fresh checkout and re-cut each patch from its own commit. Each patch owns a
fixed set of files:

| Patch | Files |
|---|---|
| `001-llama-cpp-hooks.patch` | `src/llama-model-loader.cpp`, `tools/mtmd/mtmd-model.cpp` |
| `002-llama-cpp-nemotron-dynres.patch` | `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/models/nemotron-v2-vl.cpp`, `tools/mtmd/mtmd.cpp` |
| `models/003-llama-cpp-laguna-metal.patch` | `src/models/laguna.cpp` |
| `004-llama-cpp-gemma4-budget-fill.patch` | `tools/mtmd/mtmd-model.h`, `tools/mtmd/mtmd-model.cpp`, `tools/mtmd/mtmd-image.cpp` |
| `801-clip-node-stats-meter.patch` | `tools/mtmd/mtmd-subcontext.cpp` |
| `002-metal-unary-cast-constexpr.patch` (upstream's, 04088e7c9; sorts after the fork's 002) | `ggml/src/ggml-metal/kernels/unary.metal` |
| `005-llama-cpp-dynres-pinned-overshoot.patch` | `tools/mtmd/mtmd-image.cpp` |
| `903-fix-mmq-ids-padding.patch` | `ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/mmq.cuh` |

Clone at the pinned tag **with history** — `git apply --3way` needs the
pre-image blobs, and against a `--depth 1` clone it fails with "repository
lacks the necessary blob", falls back to a direct apply, and reports the drift
as an ordinary rejection:

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout "$(cat /path/to/ollama/LLAMA_CPP_VERSION)"
```

Apply the patches in numeric order, committing after each, so every patch is
cut against the tree its predecessors produced — 004 and 005 both touch
`mtmd-image.cpp`, and cutting them from a shared working tree merges them:

```sh
git apply --3way /path/to/ollama/llama/compat/004-llama-cpp-gemma4-budget-fill.patch
# resolve any conflicts, then re-cut from the commit:
git commit -am 004
git diff HEAD~1 HEAD -- tools/mtmd/mtmd-model.h tools/mtmd/mtmd-model.cpp tools/mtmd/mtmd-image.cpp \
    > /path/to/ollama/llama/compat/004-llama-cpp-gemma4-budget-fill.patch
```

Then verify, in this order — the second step is not optional:

1. **They apply.** Configuring Ollama's build tree runs the applier:

   ```sh
   cmake -S llama/server -B /tmp/patch-check -DCMAKE_BUILD_TYPE=Release -DOLLAMA_RUNNER_DIR=
   ```

2. **They compile.** A clean 3-way application proves nothing about the
   surrounding code: b10353 moved `calc_size_preserved_ratio`'s parameters into
   a `calc_size_opt` struct, and 005's hunk applied without a conflict while
   still referencing the now-nonexistent bare `max_pixels` and `align_size`.
   Building `mtmd` from the tree configured above pulls in `llama` and so
   compiles every file the **0xx** patches touch, 001 included:

   ```sh
   cmake --build /tmp/patch-check --target mtmd -j8
   ```

   `mtmd` does **not** reach the 9xx band. Those patch `ggml/src/ggml-cuda/*`,
   which is compiled only when a GPU backend is enabled, and the configure above
   enables none. Compiling all of ggml-cuda to check one hunk is disproportionate
   — it is ~140 translation units per architecture — so configure with a backend
   and build just the objects for the patched sources. Under Ninja the object is
   discoverable from the source path:

   ```sh
   cmake -S llama/server -B /tmp/cuda-patch-check -G Ninja \
       -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
       -DCMAKE_CUDA_ARCHITECTURES=80-virtual -DOLLAMA_RUNNER_DIR=
   obj=$(ninja -C /tmp/cuda-patch-check -t targets all \
       | grep -oE '[^ :]*ggml/src/ggml-cuda/mmq\.cu\.o' | head -1)
   ninja -C /tmp/cuda-patch-check "$obj"
   ```

   Swap `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=…` for
   `-DGGML_HIP=ON -DCMAKE_HIP_PLATFORM=amd -DAMDGPU_TARGETS=gfx1151` to check the
   same sources under ROCm; ggml-hip compiles the ggml-cuda tree through HIP, so
   either backend exercises the hunk.

   To iterate against a standalone llama.cpp checkout instead, build 002/004/005
   only — 001 references `llama-ollama-compat.h`, which only Ollama's build tree
   supplies:

   ```sh
   cmake -S . -B build -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF \
       -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
   cmake --build build --target mtmd -j8
   ```

CI runs both steps on every pull request and every push to `main`: `test.yaml`'s
`patches` job configures on Linux and Windows and builds `mtmd` on Linux, and its
`patches-ggml` job compiles the objects for any ggml sources the patch set
touches, in a CUDA container. Both are deliberately ungated.

Do not rely on `test.yaml`'s `linux` job for this. Its CUDA and ROCm presets do
build the full backends, but the job is gated on `vars.SELF_HOSTED_RUNNERS` and
is skipped outright when no self-hosted runners are attached.

Frozen release lineages pin their own `LLAMA_CPP_VERSION` and carry their own
copies of these files. A regenerated patch targets one pinned tag and must not
be forward-ported to a branch whose pin has not moved.

## Implementation Notes

The compatibility code is mostly written against public APIs (`gguf.h`,
`ggml.h`, `ggml-backend.h`). A few operations rely on implementation details
because the public API does not expose equivalent mutators:

| Dependency | Use | Replacement if needed |
|---|---|---|
| Direct writes to `ggml_tensor::type` / `ne[]` / `nb[]` | Post-creation tensor reshape/retype for in-memory translation. | Add public tensor shape/type mutators. |
| `const_cast<char *>(gguf_get_tensor_name(...))` in `rename_tensor` | Renames gguf tensors in place. | Add a public `gguf_rename_tensor` helper. |
| `llama_model_loader` forward declaration from `src/llama-model-loader.h` | Opaque key for per-loader registries. The pointer is never dereferenced. | Replace registry keys with `const void *`. |

Two helpers need extra context:

- `reclaim_slot_as` repurposes an orphaned tensor slot as a synthesized tensor
  when a clip handler splits one source tensor into multiple destination
  tensors. This is needed because clip metadata loading allocates exactly enough
  tensor slots for the source file.
- Load-op registry overrides ignore the caller-provided `file_offset` when a
  registered operation exists. The operations capture their own source offsets
  at translation time, before renames change tensor names.

## Verifying that a patch actually reached a build

A compat patch that silently fails to apply produces a build that looks correct
and measures like the unpatched one. Two things that appear to prove application
and do not:

- **The build log.** `FetchContent`'s `PATCH_COMMAND` output is suppressed
  (`FETCHCONTENT_QUIET`), so `apply-git-patches.cmake`'s
  `"llama/compat: applied <file>"` lines appear in **no** Docker build log, for
  any patch. Grepping for them returns zero on a healthy build too.
- **`/usr/lib/ollama/llama-server`.** It does not carry the mtmd sources
  (`clip.cpp` before b12211). Two builds differing only in an mtmd patch ship
  byte-identical `llama-server` binaries.

**Hash the artifact that carries the patched translation unit:**

| patched source | artifact to hash |
|---|---|
| `tools/mtmd/mtmd-*.cpp`, `mtmd.cpp`, `models/*.cpp` (001, 002, 004, 005, 801; `clip.cpp` before b12211) | `/usr/lib/ollama/libmtmd.so*` |
| `src/llama-context.cpp` (802) | `/usr/lib/ollama/libllama.so*` — **not** `libmtmd.so`, and not `llama-server` |
| `ggml/src/ggml-cuda/*` (903, 906) | `/usr/lib/ollama/rocm_v7_2/libggml-hip.so`, or the CUDA equivalent |
| `ggml/src/ggml.c` (907) | `/usr/lib/ollama/libggml-base.so*` |

Glob the version suffix rather than hardcoding it — `libmtmd.so.0.4.0` exists on
b10864 and not on every payload, and `sha256sum` on a missing path prints
nothing, which reads exactly like "no difference".

```sh
docker run --rm --entrypoint sh "$IMAGE" -c 'sha256sum /usr/lib/ollama/libggml-base.so.*'
```

A patch that adds a string literal can also be grepped directly, which is the
cheapest positive check available:

```sh
docker run --rm --entrypoint sh "$IMAGE" -c \
  'grep -ac OLLAMA_CLIP_NODE_STATS /usr/lib/ollama/libmtmd.so.0.4.0'   # 801
```

Measured 2026-09-20: a compat 905 experiment was nearly discarded as "the patch
did not apply" on the strength of the two checks above — no patch lines in the
log, identical `llama-server`. `libmtmd.so` differed; the patch had applied and
the experiment was valid. Verifying the wrong artifact discards good results as
readily as it accepts bad ones.

## Diagnostics are only useful on both sides of a comparison

The 8xx band (`801-clip-node-stats-meter`) is carried on `main` and **was never
backported to `release/0.32.1-dynres`**. That was reasonable while the release
lineage was frozen, and it became a blocker the moment a payload bump needed
explaining: localising a 2026-09 vision change to the encoder or the language
model needs the node meter on **both** builds, and it exists on one. The
experiment reported "encoder output differs" purely because the baseline emitted
no lines at all.

Before retiring or freezing a lineage, carry the 8xx diagnostics onto it, or
archive an instrumented build alongside the shipped one. A diagnostic that only
exists on the build you are trying to explain cannot explain it.

## Build from a worktree, not the shared tree

`docker build` reads the working tree at the moment each stage runs. A `git
checkout` or `rebase` on another branch **while a build is in flight** silently
changes what that build compiles.

Measured 2026-09-20: a build script doing `git checkout main` raced a `rebase`
run in the same tree, and the image labelled "main" was built from an unrelated
docs commit. It happened not to matter — the delta was markdown and host-side
Python — but only because the commit hashes were checked afterwards. The image
tag said one thing and the artifact was another, and nothing in the build output
disagreed.

`git worktree add --detach <dir> <ref>` and build from there. The build then has
its own tree and cannot be moved under it.

## A compat A/B needs an arm the patch cannot affect

Verifying that a patch applied is not the same as verifying that the two images
differ **only** by the patch. A negative control — a model or path the patch
provably cannot reach — is what tells them apart.

Measured 2026-09-20: a clean-looking A/B of compat 907 showed no change on the
model it targeted, which would have been published as "the patch costs nothing".
The control model then moved deterministically, which is impossible if the arms
differed only by that patch. Chasing it produced the actual finding: the patch
DOES reach the control, the premise that excluded it was wrong, and on the
control the patch is harmful. The null result was correct and the conclusion
drawn from it would have been wrong.
