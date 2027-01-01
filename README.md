> ## This is a fork of [ollama/ollama](https://github.com/ollama/ollama)
>
> **Everything below this banner is upstream's README, describing upstream's
> work.** Ollama is theirs; this fork only adds to it, and tries to add as
> little as possible.
>
> It tracks upstream releases and carries a narrow set of changes:
>
> - **Vision-model correctness.** Image token budgets and native-aspect
>   dynamic resolution for gemma4 and nemotron, and an fp32-accumulation gate
>   for qwen2.5-vl that closes an fp16 overflow in the vision tower — a few
>   elements in millions reach `inf` on CUDA and the caption collapses into a
>   repeated glyph. Offered upstream as
>   [ollama#18070](https://github.com/ollama/ollama/pull/18070).
> - **A vision regression suite.** A preflight harness with recorded
>   per-model expectations, generated (public, no-download) trigger images,
>   and env-gated node-level instrumentation, run against every build before
>   it deploys.
> - **Fixes carried until upstream takes them**, each tracked against an
>   upstream issue or PR, and deleted from here when it lands there — the
>   [retirement register](docs/maxusai/retirement-register.md) lists every
>   carried item, what retires it, and the test that gates its deletion.
> - An experimental MLX runtime for Apple Silicon and CUDA — see the caveats
>   below before using it for anything that matters.
>
> **Current fold:** [`v0.40.26-dynres`](https://github.com/MaxusAI/ollama/releases/tag/v0.40.26-dynres)
> (`df0bcf30e`, [#549](https://github.com/MaxusAI/ollama/pull/549)): upstream v0.40.26, llama.cpp `b13665` (`868803eb5`)
> with compat patches 001, 002, 004, 005, 801, 802, 805 and 903 (only 903 changes, by one line), MLX `30cf178b`,
> MLX-C `3a683463`. On Apple Silicon, MLX also carries [#529](https://github.com/MaxusAI/ollama/pull/529).
> The tag also includes [#547](https://github.com/MaxusAI/ollama/pull/547), which gives small images at least 64 tokens on
> Qwen4. The CUDA host and gfx1151 serve a build of `main` past it, with [#555](https://github.com/MaxusAI/ollama/pull/555),
> [#556](https://github.com/MaxusAI/ollama/pull/556) and [#557](https://github.com/MaxusAI/ollama/pull/557). Apple Silicon keeps `v0.40.21-dynres`
> ([#523](https://github.com/MaxusAI/ollama/pull/523)) until it deploys this one. When the tag was cut,
> Metal had not run its gates on it. `main` moves ahead of the tags
> between folds; a tag is the fixed point to build and roll back to.
>
> **Deployed** (versions read from each server's `/api/version` when its row was last updated; the CUDA host's on 2027-01-01, gfx1151's on 2027-01-01, Apple Silicon's on 2026-12-10):
>
> | host | build | since | record |
> |---|---|---|---|
> | Apple Silicon, mlx-metal (`:11435`) | `0.40.21-dynres-0-g3f465c2`: the `v0.40.21-dynres` tag ([#523](https://github.com/MaxusAI/ollama/pull/523)), llama.cpp b12973, MLX `6a4891e5`, MLX-C `a26f2d58`. Both halves built at the tag. Preflight passes `mlx-metal-0-40-21` and `metal-0-40-21` on the stage and on production | 2026-12-10 17:53 | [the Metal leg](docs/maxusai/tasks/metal-leg-0.40.21.md), [v0.40.21 record](docs/maxusai/tasks/upstream-sync-0.40.21.md#deploy-on-apple-silicon-2026-12-10) |
> | CUDA host, ai-server (`:11497`) | `0.40.26-dynres-7-g9e51874`: `main` at `9e51874a1`, the `v0.40.26-dynres` tag plus [#555](https://github.com/MaxusAI/ollama/pull/555), which reads free GPU memory faster and tries again before it uses an old value, [#557](https://github.com/MaxusAI/ollama/pull/557), which fixes a fault in it that showed with two or more models loaded, and [#556](https://github.com/MaxusAI/ollama/pull/556), which changes nothing on CUDA. llama.cpp b13665, MLX `30cf178b`, MLX-C `3a683463`. A Go-only build: `main`'s binary on the tag's image, hash-identical in all 5,316 payload files. Preflight passes `cuda-0-40-26` and `mlx-cuda-0-40-26` on production, every check as at the tag | 2027-01-01 08:07 | [v0.40.26 record](docs/maxusai/tasks/upstream-sync-0.40.26.md#deploys-on-cuda-main-past-the-tag-2026-12-31-and-2027-01-01) |
> | AMD gfx1151 (`:11434`) | `0.40.26-dynres-7-g9e51874`: `main` at `9e51874a1`, the same commit as the CUDA host. [#556](https://github.com/MaxusAI/ollama/pull/556) moves gemma4 `e2b`'s and `e4b`'s per-layer table from system RAM to the GPU, [#555](https://github.com/MaxusAI/ollama/pull/555) makes the free-memory reading faster, and [#557](https://github.com/MaxusAI/ollama/pull/557) changes nothing with one GPU. llama.cpp b13665, native files identical to the tag's image. Two llama-server slots per model (`OLLAMA_NUM_PARALLEL=2`, set explicitly because the default is 0). The store migration stays paused. Preflight passes `rocm7-0-40-26` on the release image and on production, every check as at the tag | 2027-01-01 08:21 | [the 2027-01-01 decision](docs/maxusai/amd-upgrade-gate.md#decision-2027-01-01--main-past-v04026-promoted-the-payload-stays-at-b13665) |
> | H100 (CUDA) | `0.35.0-dynres-15-ga657392`, a build of `main` past the v0.35.0 tag | 2026-10-03 | [v0.35.0 record](docs/maxusai/tasks/upstream-sync-0.35.0.md) |
>
> The CUDA host's build carries [#487](https://github.com/MaxusAI/ollama/pull/487): without it, an MLX
> runner that can see the host's second GPU fails requests with `cudaMemcpy … invalid argument`. The hosts deployed since v0.34.4
> run the two-pass think+format flow (`OLLAMA_FORMAT_TWO_PASS=1`, [ADR 0045](docs/maxusai/adr/0045-think-format-single-pass-by-default-two-pass-in-production.md))
> and set `OLLAMA_KV_CACHE_TYPE=f16` explicitly ([#387](https://github.com/MaxusAI/ollama/pull/387)). The ai-server
> CUDA container and the Apple Silicon launchd agent also keep `OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0` (ADR 0033). Since
> v0.40.25 the CUDA container also sets `OLLAMA_KV_CACHE_DISK_SIZE=0`, so that MLX writes no conversations to disk;
> gfx1151 does not need it, because its image has no MLX. The Apple Silicon agent's plist still sets all three for
> `0.40.21-dynres-0-g3f465c2` (read on 2026-12-10). The H100's settings are in its own record.
>
> On Apple Silicon, `0.40.21-dynres-0-g3f465c2` replaced `0.40.16-dynres-0-gd50a283` on 2026-12-10, and both halves
> were built at the tag. The fold's head was gated on this host first
> ([the Metal leg](docs/maxusai/tasks/metal-leg-0.40.21.md), [#525](https://github.com/MaxusAI/ollama/pull/525)), on a
> `:11437` stage serving an APFS clone of production's store:
> - the MLX Go tests against a real libmlx: 2,671 passed, 2 failed. Both were attributed on #523: one is upstream's,
>   the other the fold's, refitted in `1b2504d8d`;
> - preflight on the fold's own profiles: `mlx-metal-0-40-21` PASS=26 SKIP=20 and `metal-0-40-21` PASS=10 SKIP=22.
>   All eight ladders re-measured byte-identical to 0-40-16's, and gemma4's image budgets did not move with
>   upstream's #20054;
> - a think-off A/B of seven models against production's previous build: valid JSON 189/189 on both, the box contract
>   111 to 112 of 140, label hits 679 to 685 of 840. OCRBench v1 rows 0–199: gemma4:31b-nvfp4 173 to 175 of 200,
>   gemma4:31b-it-q4_K_M 171 on both;
> - Qwen4's checks ran without a panic or a Metal compiler failure, and ollama#20175's PLE panic did not reproduce in
>   6,000 soak requests. Molmo 3 loads on MLX and grounds 6 of 6 points.
>
> The tag's own stage passed preflight with the same counts and the deploy smoke 4/4 (two-pass drafting in pass one on
> MLX, two-pass and an image on a converted GGUF, System One's 400). After the stopped swap of both halves
> (2026-12-10 17:53), production itself passed preflight with the same counts on both profiles, and the smoke 4/4.
>
> **Two behaviours change on Apple Silicon with this build.** The plist sets no `OLLAMA_NUM_PARALLEL`, so the MLX runner
> now picks its own slots per model from the request's context: 8 at `num_ctx` 16384 (4 for gemma4:31b), 1 or 2 at the
> trained 262144, and always 1 for Qwen4. And MLX's saved chat history is no longer capped at 8 GiB per runner: on
> macOS it is kept until free memory reaches the host's target (`mlxrunner/retention.go`).
>
> **Think-on was not run on Metal for this fold**, at the maintainer's word, so this build's think-on behaviour on
> Metal is not measured. The builds before it and their checks are in this file's history and the fold records. Every build's
> binary and payload are archived for rollback ([BINARIES.md](docs/maxusai/vision-suite/BINARIES.md)).

> Fork builds are stamped `<upstream-version>-dynres-<n>-g<sha>`; `dynres`
> names the change that started the fork, not the company that runs it.
> Fork-specific documentation, ADRs and measurements live in
> [`docs/maxusai/`](docs/maxusai/).

### What tested green for this fold

<!-- GENERATED — do not hand-edit. Regenerate on each fold from the release's
     full preflight runs:
       python3 docs/maxusai/vision-suite/preflight/release_matrix.py \
           --version <fold-version> docs/maxusai/vision-suite/preflight/runs/*.json
     Feed it FULL runs only: the generator takes the newest run per surface,
     so a later smoke (which deliberately skips probes) would overwrite green
     cells with "skipped". The release notes carry the same generated matrix.
     runs/ is gitignored; a run meant for this table is committed with `git add -f`.

     For v0.40.26-dynres the table below is the verbatim output of
       release_matrix.py --version 0.40.26-dynres runs/preflight-cuda-0426-prod-gdf0bcf3.json \
           runs/preflight-mlx-cuda-0426-prod-gdf0bcf3.json runs/preflight-rocm7-0426-prod-gdf0bcf3.json
     All three rows are production's own runs on the tag, 0.40.26-dynres-0-gdf0bcf3 (since 2026-12-30 18:09 and
     18:29). Since 2026-12-31 the CUDA host serves main past the tag (0.40.26-dynres-7-g9e51874 since
     2027-01-01); its production runs there (-prod-g1bb6eb2.json, -prod-g9e51874.json) give every check the status it has in the -prod-gdf0bcf3 runs above, so the cuda and
     mlx-cuda rows stand. gfx1151 serves the same build since 2027-01-01 08:21, and its production run there
     (preflight-rocm7-0426-prod-g9e51874.json) also gives every check the status it has above, so the rocm7 row
     stands. The Metal surfaces read "not run" until Apple Silicon serves the tag; their
     v0.40.21-dynres rows are in this file's history (#533). -->

| surface | Build identity | MLX build pin | Toolchain pin | M5 tensor path | Image size ladder | Aspect ladder | Pinned image budget | thinking on/off | Output quality | fp16 overflow canary | Runner isolation | measured on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **cuda** | green | green | skipped | n/a | green | skipped | green | green | not run | green | green | `0.40.26-dynres-0-gdf0bcf3` |
| **mlx-cuda** | skipped | green | skipped | n/a | green | skipped | skipped | skipped | not run | skipped | green | `0.40.26-dynres-0-gdf0bcf3` |
| **mlx-metal** | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | — |
| **apple-silicon-mlx** | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | — |
| **rocm7** | green | skipped | green | n/a | green | green | green | green | green | green | green | `0.40.26-dynres-0-gdf0bcf3` |
| **rocm10** | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | — |
| **cpu** | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | — |

Generated by `release_matrix.py` from recorded preflight runs. A surface with no run for this release reads *not run* — absence is shown, never assumed green. A group is reported at its weakest check, so one skipped probe does not read as a pass.

`cuda`, `mlx-cuda` and `rocm7` here are the deployed serving surfaces, measured on production itself at the
tag. Both hosts now serve `main` past the tag, and their production runs there match these check for check. The CUDA
host's post-deploy preflight runs without `--quality`, so its output quality reads *not run*. The other surfaces fill in
as their hosts build and deploy the tag. `apple-silicon-mlx` is the deprecated alias for `mlx-metal` and will disappear
from the generator with it.

### What differs from upstream, concretely

Measured against upstream ollama v0.40.13 at llama.cpp `b11963`. Every row is a
capability the fork has and upstream does not; the record column is where the
decision and its measurements live (`docs/maxusai/`). The
[retirement register](docs/maxusai/retirement-register.md) tracks when each one can go.

**Vision correctness on the llama.cpp path — the deployed engine**

| | upstream ollama | this fork | record |
|---|---|---|---|
| **nemotron-3 vision** | the nemotron3 GGUFs, which the compat layer maps to the `nemotron_v2_vl` projector, keep a fixed 512×512 canvas — **256 tokens per image**, whatever the aspect ratio. Since b11669 llama.cpp has a separate `NEMOTRON_OMNI` projector with native dynamic resolution, for natively converted GGUFs such as Nemotron 3.5; nemotron3's GGUFs do not reach it. Upstream's MLX `nemotron_h` has been native-aspect since v0.34.3 | native-aspect dynamic resolution, **256–3,328 tokens**, position embeddings interpolated to the patch grid in-graph | patch `002`, ADR 0001, [v0.40.5 fold record](docs/maxusai/tasks/upstream-sync-0.40.5.md) |
| **gemma4 image budget** | default limits **70–1,120 tokens** (40–280 before b10864); an under-budget image keeps its natural rounded grid and is letterbox-padded | every image scaled to *fill* the requested budget and snapped to gemma4's supported ladder (70/140/280/560/1120), never padded — off-ladder grids measurably break `box_2d` vertical grounding. The budget is a per-request option (`image_min_tokens`/`image_max_tokens`, defaults 70/1120) and the scheduler reloads when the resolved flags change. Upstream has since adopted the same default limits; the fill is still fork-only. Re-cut for b11963, where the sizing moved into `get_target_size()` | patch `004`, ADR 0003/0008/0016, [v0.40.13 fold record](docs/maxusai/tasks/upstream-sync-0.40.13.md) |
| **qwen2.5-vl on CUDA** | f16 vision matmuls accumulate in fp16; on some ordinary images a few elements of millions reach `inf` at `v.blk.31.ffn_down` and the caption collapses into one repeated glyph | fp32 accumulation forced for every Qwen-VL runner (`qwen2vl` and `qwen25vl`, one family under two converter spellings), keyed on the GGUF architecture. Offered upstream as [ollama#18070](https://github.com/ollama/ollama/pull/18070), still open | `llm/llama_server.go` |
| **MMQ y-tile guard on CUDA** | since b11669 the pin contains [llama.cpp#29953](https://github.com/ggml-org/llama.cpp/pull/29953), which pads src1 by the launched config's y tile. That size is computed twice, in `mmq_get_nbytes_shared()` and in the padding line, and nothing checks that the two agree | the same allocation, both computed by one helper, `ggml_cuda_mmq_get_nbytes_y_tile()`, with a compile-time `static_assert` per config table and type that it covers the kernel's y load. No runtime change. Guard-only since b11669; re-cut for b11963's `ggml_cuda_mmq_get_J_best()`, gated on sm_75 and sm_120a (every pass backed by a faulting control) and compiled with hipcc on gfx1151 | patch `903`, [the #29953 record](docs/maxusai/upstream-mmq-29953-material.md), [v0.40.13 fold record](docs/maxusai/tasks/upstream-sync-0.40.13.md) |

**Structured output and generation control**

| | upstream ollama | this fork | record |
|---|---|---|---|
| **`think` + `format` in one request** | since v0.34.4, one pass: the grammar applies from the first token, after free thinking that ends at the parser's closing strings | the same by default. `OLLAMA_FORMAT_TWO_PASS=1` keeps the fork's two-pass flow: pass one thinks without the grammar and stops at the think-close marker, and pass two answers under it. Production runs it, because on MLX it lets the thinking draft | ADR 0045 (0002/0004/0010) |
| **`format` on muse-glimmer** | the grammar binds from the first token, before the model has written its message header. With thinking off, GGUF answers `{…}<|eot|>` and MLX can write the header into the JSON; [ollama#18687](https://github.com/ollama/ollama/pull/18687), open, fixes the parser half | the format waits for the header in one pass and in two, where pass two is prefilled with ` to=user<|message|>` as harmony's is with its own | [#464](https://github.com/MaxusAI/ollama/pull/464) |
| **whitespace in structured output (MLX)** | the JSON grammar allows an unlimited whitespace run between tokens, so a stalled decode can fill `num_predict` with indentation and never close the answer | runs bounded at 22 characters per separator (`max_whitespace_cnt` on the `json_schema` element), the length of llama.cpp's longest run for a JSON schema but not its shape (any 22 whitespace characters); GGUF's `format: "json"` grammar uses llama.cpp's own rule, one per gap | ADR 0035 (proposed; amended 2026-10-12) |
| **drafting under a grammar (MLX)** | always on. Through v0.40.13 its only drafting change is DFlash2's fixed depth | on by default to match upstream; `OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0` restores the gate, and production sets it. Upstream's [ollama#18955](https://github.com/ollama/ollama/pull/18955) (v0.40.10) compacts restored recurrent state after a speculative rollback; whether that removes the retention production avoids is not measured yet | ADR 0033 |
| **KV cache type** | one global `OLLAMA_KV_CACHE_TYPE` | per model, with K/V pair syntax; production runs f16 on every platform, and a quantized cache is per model or per request | ADR 0005, ADR 0043 |
| **llama-server's prompt cache** | no `--cache-ram` for a generation model, so llama.cpp's 8192 MiB host-RAM cache is on for every GGUF model. Since v0.40.5 it passes `--cache-ram 0` for decision models only | the same by default. `prompt_cache_ram`, per model or per request, sets `--cache-ram`, and `0` turns it off: up to a fifth less time per image request on `gemma4:31b`, with the same answers. The vision harness sends `0` | ADR 0047 |

**What production's choices cost, against stock v0.34.4**

- **Two-pass think+format** (`OLLAMA_FORMAT_TWO_PASS=1`, which production sets):
  - A request prefills twice: pass two re-submits pass one's tokens.
  - `num_predict` bounds each pass, so the total can exceed it (8,290 against 8,192, measured).
  - It also handles a tool call after the thinking, and an end of turn inside it, differently.
    [ADR 0045](docs/maxusai/adr/0045-think-format-single-pass-by-default-two-pass-in-production.md) tabulates both
    flows.
  - On MLX the thinking runs as fast as a single pass that drafts under the grammar, as stock's does (level within
    the spread, measured on the fork's build with drafting on). Production turns drafting under a grammar off
    (`OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0`), because it retains memory on the qwen3.5 family, and drafts in pass one,
    which has no grammar.
  - On GGUF neither flow drafts. The two flows leave the same cases unfinished, on all five models measured on
    gfx1151.
- **The MLX runtime** is slower than the llama.cpp engine on CUDA; see [below](#mlx-runtime--experimental-and-slower-on-cuda).
- An f16 KV cache is stock's default too.

**Serving and scheduling**

| | upstream ollama | this fork | record |
|---|---|---|---|
| **MLX admission** | weights against free device memory (and, since v0.34.1, a system-memory bound on integrated GPUs) | weights + KV priced at the requested `num_ctx` + a per-architecture headroom; an explicit rung that does not fit is refused, an automatic one is clamped. A `config.json` the estimator cannot parse is named in the warning, where muse-glimmer's was once admitted on weights alone | ADR 0034, [#466](https://github.com/MaxusAI/ollama/pull/466) |
| **MLX memory ceiling** | none: the runner sets MLX's wired limit only (`SetWiredLimit`) | `OLLAMA_MLX_MEMORY_LIMIT` and a cache limit, set per runner from the admitted budget | runner knobs |
| **an explicit `num_ctx` on MLX** | the runner serves the model's maximum context whatever `num_ctx` says, so a prompt longer than the configured window is prefilled whole ([ollama#18125](https://github.com/ollama/ollama/issues/18125), open; the fork's fix was closed unmerged) | an explicit `num_ctx` becomes the runner's window: the prompt is held under it and `num_predict` capped at the remainder, as on the llama.cpp path | ADR 0050 (proposed), [#476](https://github.com/MaxusAI/ollama/pull/476) |
| **the MLX runner on a host with two CUDA GPUs** | the runner inherits every device the server sees; with a second CUDA GPU visible, requests fail in `mlx.FromValues` with `cudaMemcpy … invalid argument` | the runner sees only the GPU its admission priced, the same device filter llama-server gets | [#487](https://github.com/MaxusAI/ollama/pull/487) |
| **nvfp4 global scales** | stored in MLX's `m × 2688` form and divided back out wherever a wrapper applies the scale itself (`globalScaleFactor`, [ollama#18550](https://github.com/ollama/ollama/pull/18550)). That is not the identity in float32: 17 of gemma4:31b's 191 vision scales move one ulp | stored as the checkpoint's own multiplier `m`, with upstream's helpers defined in those terms, so every call site is exact | ADR 0039 |
| **model identity in a record** | a tag, which since v0.40.0 can hold one manifest per runner, chosen by host: `mlx` first on Apple Silicon, `llamacpp` first elsewhere | the manifest digest: the library re-published `gemma4:*-nvfp4` with bf16 vision towers under unchanged tags and config blobs, and one tag can now resolve to different weights on different hosts | ADR 0038 (proposed) |
| **gemma4 image chunk vs. generation batch (GGUF)** | the batch follows `num_ctx` (512; 1024 above 4096; 2048 above 32768). llama-server caps a non-causal model's `image_max_tokens` to the ubatch ([llama.cpp#29773](https://github.com/ggml-org/llama.cpp/pull/29773), in b11351 and still at b11963), so a top-rung gemma4 image (1120 tokens) is shrunk to the ubatch rather than split, to 1024 at a `num_ctx` from 4097 to 32768 | a gemma4 vision runner starts from the batch rung that holds its image ceiling (2048 at 1120) and steps down only when it does not fit, so the image keeps its full budget and the cap never applies | ADR 0036, [v0.40.13 fold record](docs/maxusai/tasks/upstream-sync-0.40.13.md) |
| **gemma4 on MLX** | upstream's own vision and audio tower. Since v0.34.4 it picks each image's budget from the 70/140/280/560/1120 ladder, closest to the input resolution, with no API parameter ([ollama#18603](https://github.com/ollama/ollama/pull/18603)); v0.40.0 builds `embeddinggemma-2` on the same tower, and v0.40.13 rounds small images up on the compact towers (E2B, E4B) | vision through the fork's pipeline on upstream's `MediaModel`, with the GGUF path's per-request budget (`image_min_tokens`/`image_max_tokens`, defaults 70/1120), filled and snapped to the ladder. Upstream's DFlash drafting taps (v0.40.13) are kept; the compact-tower round-up is not taken; audio is not shipped, and `embeddinggemma-2` is not taken (below) | ADR 0021 (0003/0008), [v0.40.13 fold record](docs/maxusai/tasks/upstream-sync-0.40.13.md) |
| **image budget on MLX, other architectures** | each model sizes images from its own config, with no API parameter. Since v0.40.13 qwen3.5 reads a checkpoint cap, `VisionMaxPixels` | `image_min_tokens`/`image_max_tokens` per request: nemotron_h and qwen3.5 honour both, muse-glimmer the maximum only. An unset budget leaves nemotron_h on upstream's own bounds. qwen3.5's `VisionMaxPixels` stays a ceiling: a request budget can lower it, never raise it | ADR 0048, [v0.40.5 fold record](docs/maxusai/tasks/upstream-sync-0.40.5.md), [v0.40.13 fold record](docs/maxusai/tasks/upstream-sync-0.40.13.md) |
| **transparent images (gemma4 on MLX)** | alpha dropped by RGB conversion before the resize, so the colour stored under a transparent pixel shows | composited over white before the resize, as mlx-vlm's `convert_to_rgb` does | ADR 0015 |
| **media prompts on MLX** | chunk boundaries extended around non-causal spans (`extendChunk`, since v0.34.1) | prefill chunks span-aligned around image blocks, the opening chunk included, with bidirectional expansions matched all-or-nothing; a late image is refused | ADR 0014 |
| **scheduler** | — | log sites never drop fields under contention; head-of-line and evict-all-wait fixes; attached media charged against capabilities before the load; capability advertising corrected for MLX architectures | `server/sched.go`, `images.go` |
| **panic hygiene (MLX)** | since v0.40.5 ([ollama#18886](https://github.com/ollama/ollama/pull/18886)) stateful cleanup is skipped while a panic unwinds, so a failed cleanup can no longer replace the panic | upstream's skip at every site, and the panic re-raised once wrapped, so the first panic's stack still reaches the log and the client; the pipeline teardown keeps the fork's own guard | `mlxrunner/unwind.go`, [v0.40.5 fold record](docs/maxusai/tasks/upstream-sync-0.40.5.md) |

**Not taken from upstream**

- **`embeddinggemma-2`**, upstream's multimodal embedding model on MLX (v0.40.0,
  [ollama#18820](https://github.com/ollama/ollama/pull/18820)). It is built on upstream's gemma4 image and audio
  code, which the fork replaced with its own pipeline. It is deferred with the question of that pipeline
  ([fold record](docs/maxusai/tasks/upstream-sync-0.40.2.md)). On the fork, the model fails to load as an unknown
  architecture.
- **gemma4 audio on MLX**, not shipped since the fork took over gemma4's media path (ADR 0021). A gemma4
  safetensors model does not advertise audio, including one on upstream's new `gemma4-nemotron` renderer
  ([v0.40.13 fold record](docs/maxusai/tasks/upstream-sync-0.40.13.md)).

**Measurement — nothing comparable upstream**

| | this fork | record |
|---|---|---|
| **vision regression suite** | preflight with versioned per-model expectations, generated (public, no-download) trigger images, an env-gated node-level meter, and a generated release matrix — run before every deploy | ADR 0011/0012, patch `801` |
| **campaigns** | five report templates rendered only by generators; per-request memory and drafting analysis; bbox conformance scoped to image geometry | ADR 0012/0028/0030 |
| **bounding-box protocol** | requests pin **norm-1000** and carry a self-calibrating anchor, so the model's internal resize cannot contaminate coordinates: **111 of 112** cells convert cleanly across 14 geometries × 4 models × 2 think modes. A protocol and its measurements, not a runtime change | ADR 0027/0030 |
| **fork identity** | builds stamped `<upstream>-dynres-<n>-g<sha>`, a tag per fold, release notes carrying the generated matrix | ADR 0032 |

### Request options, and what each does to the runner

Set per request (`options` on `/api/chat` and `/api/generate`) or per model (a Modelfile `PARAMETER`, or the
params a tag ships); the request wins. On the llama.cpp runner each is a launch flag, so a value that changes how
llama-server would start reloads the model. The MLX scheduler reloads only on `num_ctx`.

| option | from | llama.cpp (GGUF) | MLX | reloads |
|---|---|---|---|---|
| `num_ctx` | upstream | `-c` | the KV the admission prices | yes, both |
| `image_min_tokens`, `image_max_tokens` | fork | `--image-min-tokens` / `--image-max-tokens` for gemma4 (filled and snapped to its 70–1120 ladder) and nemotron_h_omni; the qwen VL family always gets a minimum of 1024 and qwen4 one of 64; every other arch ignores them, muse-glimmer included (its projector caps an image at 4096) | per request: gemma4, qwen3.5 and nemotron_h honour both; muse-glimmer honours the maximum only (unset: 4096, its projector's cap). An explicit 70 or 1120 is honoured like any other value (ADR 0048) | GGUF: when the resolved flags change |
| `kv_cache_type` | fork | `--cache-type-k` / `--cache-type-v`; a `K/V` pair sets them apart | not read | GGUF: yes |
| `prompt_cache_ram` | fork | `--cache-ram` in MiB; `0` turns llama.cpp's 8192 MiB host-RAM prompt cache off | not read | GGUF: yes |
| `draft_num_predict` | upstream | `--spec-draft-n-max` when the model has a drafter (a separate draft defaults to 4; muse-glimmer's `-dflash` tags ship 3); `0` turns drafting off | per request, without a reload: `0` turns drafting off and `N` caps the depth the runner adapts; unset drafts whenever the model carries a drafter | GGUF: yes |

Server-wide, with no per-request form: `OLLAMA_FORMAT_TWO_PASS`, `OLLAMA_MLX_DRAFT_UNDER_GRAMMAR`,
`OLLAMA_KV_CACHE_TYPE` (the default `kv_cache_type`) and `OLLAMA_MLX_MEMORY_LIMIT`. Production's values are in the
banner above.

### MLX runtime — experimental, and slower on CUDA

It works. Models load, stay resident and generate correct output on both
Metal and CUDA. But it is not the path to reach for by default:

- **On CUDA it runs at 34–75% of the `cuda` path's decode throughput, median
  46%.** Measured across four matched model pairs on one host, one server
  process — [full report](docs/maxusai/vision-benchmark-mlx-cuda-vs-cuda-2026-08-30.md).
  "Roughly half" is a fair central estimate and a poor description of any
  single case: the spread is 2.2× and it is not architectural (the two dense
  pairs sit at 75% and 53%, the two MoE at 34% and 39%). Two of the four
  `mlx-cuda` arms had no stable throughput to quote at all. The report is dated:
  it measured `0.33.2-dynres-5-g2b95b4a` on 2026-08-30. The MLX pin has moved
  since then, to `065ec468` in v0.40.13, and the matched comparison has not been
  re-run.
- **Its bigger cost is variance, not speed.**
  - **Throughput.** `mlx-cuda`'s per-request spread is ~5× the `cuda` path's and
    reaches 46% within a single arm — same host, same prompt, back to back —
    while every `cuda` arm held inside ±1.5% first time. It is per-model:
    `gemma4:31b-nvfp4` reproduced to 1.1% across four independent measurements.
  - **Output.** At temperature 0 a drafted request takes its own path every
    time. Even undrafted, each cold load takes its own greedy trajectory. The
    same gemma4:26b request finished 1 to 3 times in 5 cold loads, depending on
    the prompt. On the `cuda` path, the same request repeats byte for byte
    ([v0.34.4 fold record](docs/maxusai/tasks/upstream-sync-0.34.4.md): the
    drafting probe, and open item 8).

  For anything that sets a timeout or compares two builds, this matters more
  than the ratio. Compare MLX builds with repeats, never single runs.
- **Structured output with thinking depends on drafting.** Such a request
  thinks 1.5–1.7× faster when its thinking drafts. Production runs the two-pass
  flow, which lets it draft ([ADR 0045](docs/maxusai/adr/0045-think-format-single-pass-by-default-two-pass-in-production.md)).
- **Two traps, both measured:**
  - **Pin `num_ctx`.** Unset, the default is derived from total VRAM: 262144 on
    the CUDA host's 105.5 GiB. That collapses decode 25×, to 1.48 tok/s against
    37.97 at 8192
    ([record](docs/maxusai/grammar-speculation-measured-inert.md)).
  - **Persist the kernel cache.** Without `MLX_PTX_CACHE_DIR`, every fresh
    container recompiles MLX's JIT kernels, so its first request takes 10–15
    minutes. Keep one cache directory per GPU architecture
    ([vision-suite README](docs/maxusai/vision-suite/README.md)).
- **On Metal it is the other way round.** A matched campaign measured MLX
  ~2.4× faster than llama-server (gemma4 12b: 121 vs 50 tok/s decode;
  [2026-08-08](docs/maxusai/vision-campaign-2026-08-08-mlx.md), single samples,
  directional only). So the CUDA gap is CUDA-specific, not an MLX property — do
  not generalise either number to the other platform.
- **Engine and quantization move together in every figure above** — nvfp4 on
  MLX against q4_K_M on GGUF, because those are the artefacts that exist. So
  the throughput numbers describe the two stacks **as shipped**, not the
  engine in isolation, and the same confound makes MLX-vs-GGUF *quality* an
  uncontrolled comparison: a quality difference cannot be attributed to the
  engine either. Nobody has separated them; until someone does, treat "which
  is better" as open.
- **It is converging with upstream's own MLX work**, and is expected to be
  superseded by it.
  - The fork has retired its constrained-sampling layer in favour of upstream's
    engine (ADR 0033).
  - Since v0.34.4 it follows upstream's single-pass structured outputs by
    default (ADR 0045).
  - What remains fork-only on MLX is in the tables above.

Use GGML/llama-server for anything where throughput or comparability matters.

Every row in the tables above is a delta we would rather not have. Each is
offered upstream where it is upstream's to take, and deleted from here once it
lands there. The Qwen-VL accumulation gate
([ollama#18070](https://github.com/ollama/ollama/pull/18070)) is filed and pending.
Upstream closed the MMQ padding fix ([llama.cpp#27044](https://github.com/ggml-org/llama.cpp/pull/27044))
for its narrower [#29941](https://github.com/ggml-org/llama.cpp/pull/29941), and then fixed the reads in
[#29953](https://github.com/ggml-org/llama.cpp/pull/29953), in the pin since b11669. So `903`'s backport of it
retired at that fold, and `903` carries only the y-tile guard, which upstream has no counterpart for. The gemma4
tiling revert (`908`) was never upstream's to take: `ce8caa6e6` loses no precision in llama.cpp's
`test-backend-ops`, so the revert was the fork's own choice to keep production's gated numerics. It retired on
`main` at b11963, where its loop-rate gate is met ([#505](https://github.com/MaxusAI/ollama/pull/505));
`v0.40.13-dynres` is the last tag that carries it.

---

<p align="center">
  <a href="https://ollama.com">
    <img src="https://github.com/ollama/ollama/assets/3325447/0d0b44e2-8f4a-4e99-9b52-a5c1c741c8f7" alt="ollama" width="200"/>
  </a>
</p>

# Ollama

Start building with open models. Access the latest releases locally or in the cloud with complete privacy.

## Download

### macOS

```shell
curl -fsSL https://ollama.com/install.sh | sh
```

or [download manually](https://ollama.com/download/Ollama.dmg)

### Windows

```shell
irm https://ollama.com/install.ps1 | iex
```

or [download manually](https://ollama.com/download/OllamaSetup.exe)

### Linux

```shell
curl -fsSL https://ollama.com/install.sh | sh
```

[Manual install instructions](https://docs.ollama.com/linux#manual-install)

### Docker

The official [Ollama Docker image](https://hub.docker.com/r/ollama/ollama) `ollama/ollama` is available on Docker Hub.

### Libraries

- [ollama-python](https://github.com/ollama/ollama-python)
- [ollama-js](https://github.com/ollama/ollama-js)

### Community

- [Discord](https://discord.gg/ollama)
- [𝕏 (Twitter)](https://x.com/ollama)
- [Reddit](https://reddit.com/r/ollama)

## Get started

```
ollama
```

You'll be prompted to run a model or connect Ollama to your existing agents or applications such as `Claude Code`, `OpenClaw`, `OpenCode` , `Codex`, `Copilot`,  and more.

### Coding

To launch a specific integration:

```
ollama launch claude
```

Supported integrations include [Claude Code](https://docs.ollama.com/integrations/claude-code), [Codex](https://docs.ollama.com/integrations/codex), [Copilot CLI](https://docs.ollama.com/integrations/copilot-cli), [DeepSeek Harness](https://docs.ollama.com/integrations/deepseek-harness), [Droid](https://docs.ollama.com/integrations/droid), and [OpenCode](https://docs.ollama.com/integrations/opencode).

### AI assistant

Use [OpenClaw](https://docs.ollama.com/integrations/openclaw) to turn Ollama into a personal AI assistant across WhatsApp, Telegram, Slack, Discord, and more:

```
ollama launch openclaw
```

### Chat with a model

Run and chat with [Gemma 4](https://ollama.com/library/gemma4):

```
ollama run gemma4
```

See [ollama.com/library](https://ollama.com/library) for the full list.

See the [quickstart guide](https://docs.ollama.com/quickstart) for more details.

## REST API

Ollama has a REST API for running and managing models.

```
curl http://localhost:11434/api/chat -d '{
  "model": "gemma4",
  "messages": [{
    "role": "user",
    "content": "Why is the sky blue?"
  }],
  "stream": false
}'
```

See the [API documentation](https://docs.ollama.com/api) for all endpoints.

### Python

```
pip install ollama
```

```python
from ollama import chat

response = chat(model='gemma4', messages=[
  {
    'role': 'user',
    'content': 'Why is the sky blue?',
  },
])
print(response.message.content)
```

### JavaScript

```
npm i ollama
```

```javascript
import ollama from "ollama";

const response = await ollama.chat({
  model: "gemma4",
  messages: [{ role: "user", content: "Why is the sky blue?" }],
});
console.log(response.message.content);
```

## Supported backends

- [llama.cpp](https://github.com/ggml-org/llama.cpp) project founded by Georgi Gerganov.

## Documentation

- [CLI reference](https://docs.ollama.com/cli)
- [REST API reference](https://docs.ollama.com/api)
- [Importing models](https://docs.ollama.com/import)
- [Modelfile reference](https://docs.ollama.com/modelfile)
- [Building from source](https://github.com/ollama/ollama/blob/main/docs/development.md)

## Community Integrations

> Want to add your project? Open a pull request.

### Chat Interfaces

#### Web

- [Open WebUI](https://github.com/open-webui/open-webui) - Extensible, self-hosted AI interface
- [Onyx](https://github.com/onyx-dot-app/onyx) - Connected AI workspace
- [LibreChat](https://github.com/danny-avila/LibreChat) - Enhanced ChatGPT clone with multi-provider support
- [Lobe Chat](https://github.com/lobehub/lobe-chat) - Modern chat framework with plugin ecosystem ([docs](https://lobehub.com/docs/self-hosting/examples/ollama))
- [NextChat](https://github.com/ChatGPTNextWeb/ChatGPT-Next-Web) - Cross-platform ChatGPT UI ([docs](https://docs.nextchat.dev/models/ollama))
- [Perplexica](https://github.com/ItzCrazyKns/Perplexica) - AI-powered search engine, open-source Perplexity alternative
- [big-AGI](https://github.com/enricoros/big-AGI) - AI suite for professionals
- [Lollms WebUI](https://github.com/ParisNeo/lollms-webui) - Multi-model web interface
- [ChatOllama](https://github.com/sugarforever/chat-ollama) - Chatbot with knowledge bases
- [Bionic GPT](https://github.com/bionic-gpt/bionic-gpt) - On-premise AI platform
- [Chatbot UI](https://github.com/ivanfioravanti/chatbot-ollama) - ChatGPT-style web interface
- [Hollama](https://github.com/fmaclen/hollama) - Minimal web interface
- [Chatbox](https://github.com/Bin-Huang/Chatbox) - Desktop and web AI client
- [chat](https://github.com/swuecho/chat) - Chat web app for teams
- [Ollama RAG Chatbot](https://github.com/datvodinh/rag-chatbot.git) - Chat with multiple PDFs using RAG
- [Tkinter-based client](https://github.com/chyok/ollama-gui) - Python desktop client

#### Desktop

- [Dify.AI](https://github.com/langgenius/dify) - LLM app development platform
- [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) - All-in-one AI app for Mac, Windows, and Linux
- [Maid](https://github.com/Mobile-Artificial-Intelligence/maid) - Cross-platform mobile and desktop client
- [Witsy](https://github.com/nbonamy/witsy) - AI desktop app for Mac, Windows, and Linux
- [Cherry Studio](https://github.com/kangfenmao/cherry-studio) - Multi-provider desktop client
- [Ollama App](https://github.com/JHubi1/ollama-app) - Multi-platform client for desktop and mobile
- [PyGPT](https://github.com/szczyglis-dev/py-gpt) - AI desktop assistant for Linux, Windows, and Mac
- [Alpaca](https://github.com/Jeffser/Alpaca) - GTK4 client for Linux and macOS
- [SwiftChat](https://github.com/aws-samples/swift-chat) - Cross-platform including iOS, Android, and Apple Vision Pro
- [Enchanted](https://github.com/AugustDev/enchanted) - Native macOS and iOS client
- [RWKV-Runner](https://github.com/josStorer/RWKV-Runner) - Multi-model desktop runner
- [Ollama Grid Search](https://github.com/dezoito/ollama-grid-search) - Evaluate and compare models
- [macai](https://github.com/Renset/macai) - macOS client for Ollama and ChatGPT
- [AI Studio](https://github.com/MindWorkAI/AI-Studio) - Multi-provider desktop IDE
- [Reins](https://github.com/ibrahimcetin/reins) - Parameter tuning and reasoning model support
- [ConfiChat](https://github.com/1runeberg/confichat) - Privacy-focused with optional encryption
- [LLocal.in](https://github.com/kartikm7/llocal) - Electron desktop client
- [MindMac](https://mindmac.app) - AI chat client for Mac
- [Msty](https://msty.app) - Multi-model desktop client
- [BoltAI for Mac](https://boltai.com) - AI chat client for Mac
- [IntelliBar](https://intellibar.app/) - AI-powered assistant for macOS
- [Kerlig AI](https://www.kerlig.com/) - AI writing assistant for macOS
- [Hillnote](https://hillnote.com) - Markdown-first AI workspace
- [Perfect Memory AI](https://www.perfectmemory.ai/) - Productivity AI personalized by screen and meeting history

#### Mobile

- [Ollama Android Chat](https://github.com/sunshine0523/OllamaServer) - One-click Ollama on Android
- [Quock](https://github.com/matteocelani/quock) - Native iOS client for Ollama Cloud

> SwiftChat, Enchanted, Maid, Ollama App, Reins, and ConfiChat listed above also support mobile platforms.

### Code Editors & Development

- [Cline](https://github.com/cline/cline) - VS Code extension for multi-file/whole-repo coding
- [Continue](https://github.com/continuedev/continue) - Open-source AI code assistant for any IDE
- [Void](https://github.com/voideditor/void) - Open source AI code editor, Cursor alternative
- [Copilot for Obsidian](https://github.com/logancyang/obsidian-copilot) - AI assistant for Obsidian
- [twinny](https://github.com/rjmacarthy/twinny) - Copilot and Copilot chat alternative
- [gptel Emacs client](https://github.com/karthink/gptel) - LLM client for Emacs
- [Ollama Copilot](https://github.com/bernardo-bruning/ollama-copilot) - Use Ollama as GitHub Copilot
- [Obsidian Local GPT](https://github.com/pfrankov/obsidian-local-gpt) - Local AI for Obsidian
- [Ellama Emacs client](https://github.com/s-kostyaev/ellama) - LLM tool for Emacs
- [orbiton](https://github.com/xyproto/orbiton) - Config-free text editor with Ollama tab completion
- [AI ST Completion](https://github.com/yaroslavyaroslav/OpenAI-sublime-text) - Sublime Text 4 AI assistant
- [VT Code](https://github.com/vinhnx/vtcode) - Rust-based terminal coding agent with Tree-sitter
- [QodeAssist](https://github.com/Palm1r/QodeAssist) - AI coding assistant for Qt Creator
- [AI Toolkit for VS Code](https://aka.ms/ai-tooklit/ollama-docs) - Microsoft-official VS Code extension
- [Open Interpreter](https://docs.openinterpreter.com/language-model-setup/local-models/ollama) - Natural language interface for computers
- [oxi](https://github.com/maziluiosif/oxi) - Native Rust desktop coding agent with editor, Git panel and terminal

### Libraries & SDKs

- [LiteLLM](https://github.com/BerriAI/litellm) - Unified API for 100+ LLM providers
- [Semantic Kernel](https://github.com/microsoft/semantic-kernel/tree/main/python/semantic_kernel/connectors/ai/ollama) - Microsoft AI orchestration SDK
- [LangChain4j](https://github.com/langchain4j/langchain4j) - Java LangChain ([example](https://github.com/langchain4j/langchain4j-examples/tree/main/ollama-examples/src/main/java))
- [LangChainGo](https://github.com/tmc/langchaingo/) - Go LangChain ([example](https://github.com/tmc/langchaingo/tree/main/examples/ollama-completion-example))
- [Spring AI](https://github.com/spring-projects/spring-ai) - Spring framework AI support ([docs](https://docs.spring.io/spring-ai/reference/api/chat/ollama-chat.html))
- [LangChain](https://python.langchain.com/docs/integrations/chat/ollama/) and [LangChain.js](https://js.langchain.com/docs/integrations/chat/ollama/) with [example](https://js.langchain.com/docs/tutorials/local_rag/)
- [Ollama for Ruby](https://github.com/crmne/ruby_llm) - Ruby LLM library
- [any-llm](https://github.com/mozilla-ai/any-llm) - Unified LLM interface by Mozilla
- [OllamaSharp for .NET](https://github.com/awaescher/OllamaSharp) - .NET SDK
- [LangChainRust](https://github.com/Abraxas-365/langchain-rust) - Rust LangChain ([example](https://github.com/Abraxas-365/langchain-rust/blob/main/examples/llm_ollama.rs))
- [Agents-Flex for Java](https://github.com/agents-flex/agents-flex) - Java agent framework ([example](https://github.com/agents-flex/agents-flex/tree/main/agents-flex-chat/agents-flex-chat-ollama))
- [Elixir LangChain](https://github.com/brainlid/langchain) - Elixir LangChain
- [Ollama-rs for Rust](https://github.com/pepperoni21/ollama-rs) - Rust SDK
- [LangChain for .NET](https://github.com/tryAGI/LangChain) - .NET LangChain ([example](https://github.com/tryAGI/LangChain/blob/main/examples/LangChain.Samples.OpenAI/Program.cs))
- [chromem-go](https://github.com/philippgille/chromem-go) - Go vector database with Ollama embeddings ([example](https://github.com/philippgille/chromem-go/tree/v0.5.0/examples/rag-wikipedia-ollama))
- [LangChainDart](https://github.com/davidmigloz/langchain_dart) - Dart LangChain
- [LlmTornado](https://github.com/lofcz/llmtornado) - Unified C# interface for multiple inference APIs
- [Ollama4j for Java](https://github.com/ollama4j/ollama4j) - Java SDK
- [Ollama for Laravel](https://github.com/cloudstudio/ollama-laravel) - Laravel integration
- [Ollama for Swift](https://github.com/mattt/ollama-swift) - Swift SDK
- [LlamaIndex](https://docs.llamaindex.ai/en/stable/examples/llm/ollama/) and [LlamaIndexTS](https://developers.llamaindex.ai/typescript/framework/modules/models/llms/ollama/) - Data framework for LLM apps
- [Haystack](https://github.com/deepset-ai/haystack-integrations/blob/main/integrations/ollama.md) - AI pipeline framework
- [Firebase Genkit](https://firebase.google.com/docs/genkit/plugins/ollama) - Google AI framework
- [Ollama-hpp for C++](https://github.com/jmont-dev/ollama-hpp) - C++ SDK
- [PromptingTools.jl](https://github.com/svilupp/PromptingTools.jl) - Julia LLM toolkit ([example](https://svilupp.github.io/PromptingTools.jl/dev/examples/working_with_ollama))
- [Ollama for R - rollama](https://github.com/JBGruber/rollama) - R SDK
- [Portkey](https://portkey.ai/docs/welcome/integration-guides/ollama) - AI gateway
- [Testcontainers](https://testcontainers.com/modules/ollama/) - Container-based testing
- [LLPhant](https://github.com/theodo-group/LLPhant?tab=readme-ov-file#ollama) - PHP AI framework

### Frameworks & Agents

- [AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/blob/master/docs/platform/ollama.md) - Autonomous AI agent platform
- [crewAI](https://github.com/crewAIInc/crewAI) - Multi-agent orchestration framework
- [Strands Agents](https://github.com/strands-agents/sdk-python) - Model-driven agent building by AWS
- [Cheshire Cat](https://github.com/cheshire-cat-ai/core) - AI assistant framework
- [any-agent](https://github.com/mozilla-ai/any-agent) - Unified agent framework interface by Mozilla
- [Stakpak](https://github.com/stakpak/agent) - Open source DevOps agent
- [Hexabot](https://github.com/hexastack/hexabot) - Conversational AI builder
- [Neuro SAN](https://github.com/cognizant-ai-lab/neuro-san-studio) - Multi-agent orchestration ([docs](https://github.com/cognizant-ai-lab/neuro-san-studio/blob/main/docs/user_guide.md#ollama))

### RAG & Knowledge Bases

- [RAGFlow](https://github.com/infiniflow/ragflow) - RAG engine based on deep document understanding
- [R2R](https://github.com/SciPhi-AI/R2R) - Open-source RAG engine
- [MaxKB](https://github.com/1Panel-dev/MaxKB/) - Ready-to-use RAG chatbot
- [Minima](https://github.com/dmayboroda/minima) - On-premises or fully local RAG
- [Chipper](https://github.com/TilmanGriesel/chipper) - AI interface with Haystack RAG
- [ARGO](https://github.com/xark-argo/argo) - RAG and deep research on Mac/Windows/Linux
- [Archyve](https://github.com/nickthecook/archyve) - RAG-enabling document library
- [Casibase](https://casibase.org) - AI knowledge base with RAG and SSO
- [BrainSoup](https://www.nurgo-software.com/products/brainsoup) - Native client with RAG and multi-agent automation

### Bots & Messaging

- [LangBot](https://github.com/RockChinQ/LangBot) - Multi-platform messaging bots with agents and RAG
- [AstrBot](https://github.com/AstrBotDevs/AstrBot/) - Multi-platform chatbot with RAG and plugins
- [Discord-Ollama Chat Bot](https://github.com/kevinthedang/discord-ollama) - TypeScript Discord bot
- [Ollama Telegram Bot](https://github.com/ruecat/ollama-telegram) - Telegram bot
- [LLM Telegram Bot](https://github.com/innightwolfsleep/llm_telegram_bot) - Telegram bot for roleplay

### Terminal & CLI

- [aichat](https://github.com/sigoden/aichat) - All-in-one LLM CLI with Shell Assistant, RAG, and AI tools
- [oterm](https://github.com/ggozad/oterm) - Terminal client for Ollama
- [gollama](https://github.com/sammcj/gollama) - Go-based model manager for Ollama
- [tlm](https://github.com/yusufcanb/tlm) - Local shell copilot
- [tenere](https://github.com/pythops/tenere) - TUI for LLMs
- [ParLlama](https://github.com/paulrobello/parllama) - TUI for Ollama
- [llm-ollama](https://github.com/taketwo/llm-ollama) - Plugin for [Datasette's LLM CLI](https://llm.datasette.io/en/stable/)
- [ShellOracle](https://github.com/djcopley/ShellOracle) - Shell command suggestions
- [LLM-X](https://github.com/mrdjohnson/llm-x) - Progressive web app for LLMs
- [cmdh](https://github.com/pgibler/cmdh) - Natural language to shell commands
- [VT](https://github.com/vinhnx/vt.ai) - Minimal multimodal AI chat app

### Productivity & Apps

- [AppFlowy](https://github.com/AppFlowy-IO/AppFlowy) - AI collaborative workspace, self-hostable Notion alternative
- [Screenpipe](https://github.com/mediar-ai/screenpipe) - 24/7 screen and mic recording with AI-powered search
- [Vibe](https://github.com/thewh1teagle/vibe) - Transcribe and analyze meetings
- [Page Assist](https://github.com/n4ze3m/page-assist) - Chrome extension for AI-powered browsing
- [NativeMind](https://github.com/NativeMindBrowser/NativeMindExtension) - Private, on-device browser AI assistant
- [Ollama Fortress](https://github.com/ParisNeo/ollama_proxy_server) - Security proxy for Ollama
- [1Panel](https://github.com/1Panel-dev/1Panel/) - Web-based Linux server management
- [Writeopia](https://github.com/Writeopia/Writeopia) - Text editor with Ollama integration
- [QA-Pilot](https://github.com/reid41/QA-Pilot) - GitHub code repository understanding
- [Raycast extension](https://github.com/MassimilianoPasquini97/raycast_ollama) - Ollama in Raycast
- [Painting Droid](https://github.com/mateuszmigas/painting-droid) - Painting app with AI integrations
- [Serene Pub](https://github.com/doolijb/serene-pub) - AI roleplaying app
- [Mayan EDMS](https://gitlab.com/mayan-edms/mayan-edms) - Document management with Ollama workflows
- [TagSpaces](https://www.tagspaces.org) - File management with [AI tagging](https://docs.tagspaces.org/ai/)

### Observability & Monitoring

- [Opik](https://www.comet.com/docs/opik/cookbook/ollama) - Debug, evaluate, and monitor LLM applications
- [OpenLIT](https://github.com/openlit/openlit) - OpenTelemetry-native monitoring for Ollama and GPUs
- [Lunary](https://lunary.ai/docs/integrations/ollama) - LLM observability with analytics and PII masking
- [Langfuse](https://langfuse.com/docs/integrations/ollama) - Open source LLM observability
- [HoneyHive](https://docs.honeyhive.ai/integrations/ollama) - AI observability and evaluation for agents
- [MLflow Tracing](https://mlflow.org/docs/latest/llms/tracing/index.html#automatic-tracing) - Open source LLM observability

### Database & Embeddings

- [pgai](https://github.com/timescale/pgai) - PostgreSQL as a vector database ([guide](https://github.com/timescale/pgai/blob/main/docs/vectorizer-quick-start.md))
- [MindsDB](https://docs.mindsdb.com/integrations/ai-engines/ollama) - Connect Ollama with 200+ data platforms
- [chromem-go](https://github.com/philippgille/chromem-go/blob/v0.5.0/embed_ollama.go) - Embeddable vector database for Go ([example](https://github.com/philippgille/chromem-go/tree/v0.5.0/examples/rag-wikipedia-ollama))
- [Kangaroo](https://github.com/dbkangaroo/kangaroo) - AI-powered SQL client

### Infrastructure & Deployment

#### Cloud

- [Google Cloud](https://cloud.google.com/run/docs/tutorials/gpu-gemma2-with-ollama)
- [Fly.io](https://fly.io/docs/python/do-more/add-ollama/)
- [Koyeb](https://www.koyeb.com/deploy/ollama)
- [Harbor](https://github.com/av/harbor) - Containerized LLM toolkit with Ollama as default backend

#### Package Managers

- [Pacman](https://archlinux.org/packages/extra/x86_64/ollama/)
- [Homebrew](https://formulae.brew.sh/formula/ollama)
- [Nix package](https://search.nixos.org/packages?show=ollama&from=0&size=50&sort=relevance&type=packages&query=ollama)
- [Helm Chart](https://artifacthub.io/packages/helm/ollama-helm/ollama)
- [Gentoo](https://github.com/gentoo/gentoo/tree/master/sci-ml/ollama)
- [Flox](https://flox.dev/blog/ollama-part-one)
- [Guix channel](https://codeberg.org/tusharhero/ollama-guix)
