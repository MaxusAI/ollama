# TASK: fold upstream v0.40.25

Upstream [v0.40.25](https://github.com/ollama/ollama/releases/tag/v0.40.25) (2026-12-19) folds onto `main` at
`194148fe3`: the v0.40.21-dynres tag, the two scheduler fixes (#534, #536) and the record of their deploy (#537).
- **Size:** v0.40.21..v0.40.25 is 118 commits, 651 files, +72,852/−11,716. It takes v0.40.22, .23 and .24 on the way.
- **Where:** branch `task/upstream-sync-0.40.25`, on the CUDA host (`ai-server/mlx-cuda`).
- **What upstream brings:**
  - MLX saves inactive conversations to disk and restores them (v0.40.22, on by default; see "Before the deploy");
  - models: DeepSeek V4.1 Flash, GLM 5.3, Nemotron 3.5 Decision, Clef 2, D3.1 nano, MolmoWeb2, NemoChonk,
    muse-glimmer-1.5;
  - MLX stop sequences, batched speculative decoding, and prompts split into markup and message text, so that text
    which spells a control token stays text;
  - GGUF and MLX streams that end without a final response are an error, where they used to read as complete.

## Status (updated 2026-12-29)

| gate | state |
|---|---|
| 1, the merge | **done**: `7462d4d31`. 20 conflicted files, resolved below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` with Go 1.26.12 (86 packages ok). The MLX tests skip there, without libmlx; `mlxtest-0425.sh` runs them on the image's CUDA payload |
| 2, docs and paths | **clean**: `check_source_paths.py --changed-since origin/main` resolves every reference |
| 3, the patch series | **re-cut and compiling**: all eight patches apply in order to a fresh b13494 (`22089e2be`) with plain `git apply` (below). The patched `libmtmd` and the compat sources compile. **903's compile gate passes** on sm_75 and sm_120a, its mutation firing in all four CUDA tables (`tasks/mmq-compile-0425.sh`). The guard-page gate has its own row |
| 4, image | **built** 2026-12-20 18:56 in 3 h 27 min: `maxusai/ollama:sync-0.40.25-fold` from `e7ba32554`, stamp `0.40.21-dynres-10-ge7ba325`, llama-server `22089e2be`, libmlx `0.32.5-108-g30cf178`. What this image serves has changed twice since, in Go only: #543 and #545. #541 also edits build files that the CUDA stages copy (`cmake/local.cmake`, `cmake/mlx-carry.cmake`, `mlx/CMakeLists.txt`), but off Apple they resolve to the same empty patch list as before, so a rebuilt CUDA payload should come out the same. That is by reading the CMake and running it in script mode; no CUDA payload was built from the merged tree. The deploy therefore swaps the tag's Go binary onto this image. **That pairing is checked** (2026-12-22, `8a9891a67` on this image, stamp `0.40.21-dynres-32-g8a9891a`, all 5,316 payload files hash-identical): preflight `cuda` PASS=21 SKIP=8 and `mlx-cuda` PASS=11 SKIP=18, every check with the canary's status, 0 `cudaMemcpy` errors, 0 OOMs. The CUDA profiles have no qwen3-vl row, so #543 had its own probe: one 3840×2160 page on `qwen3-vl:4b-thinking` counts 4,082 image tokens on the image's own binary and 8,162 on the new one (2 are markers), reads 14 and 17 of its 18 codes (one page, one run), and takes 7.1 and 8.9 GiB after the load. **Both preflights pass again with #544 and #545 merged** (17:48-17:59, stamp `0.40.21-dynres-36-g537e92b`, a trial merge with the tree of `73d932250`), all 58 checks with the same status, 0 `cudaMemcpy` errors, 0 OOMs; #545 has its own probe too (below). With #542, #543 and #541 merged (`0008f2b06`), `go build`, `go vet`, `go test ./...` (86 packages) and `test_verdicts.py` (319 tests) pass |
| MLX tests | **the twelve tests the fold ported pass** (scale test, vision goldens and e2e among them, none skipped), on the image's payload on sm_120a. The first chain had stopped here without running a test: `golang:1.26` is go 1.26.11, `go.mod` asks for 1.26.12, and the driver did not let Go fetch it (fixed in `84a8f09ab`). Of 45 failing tests, 5 are v0.40.21's known reds and about 36 are upstream's disk-cache tests refusing a `/tmp` on the root disk (driver fixed in `da95fef35`). **The fork fails no MLX test that upstream's own v0.40.25 tree passes** on the same payload and GPU (below) |
| 903 guard-page gate | **passes** on sm_75 and sm_120a (`tasks/mmq-0425-gate.sh`); the fused kernels are reached on sm_75 |
| 5, canary and preflight | **passes**, 19:56-21:03: all six ladders equal v0.40.21's, apart from qwen35's max now being a flag. Preflight `cuda` PASS=21 SKIP=8 and `mlx-cuda` PASS=11 SKIP=18, every check with the status it had in v0.40.21's canary; the qwen2.5vl poison probe passes; 0 `cudaMemcpy` errors, 0 OOMs. **Profiles committed:** `cuda-0-40-25` / `mlx-cuda-0-40-25` and `[poison.cuda-0-40-25]`; `test_verdicts.py` passed 304 tests at that commit, and a wrong pin, a missing poison entry, a pattern that also claims the interim stamp and a `["min"]` qwen35 row each fail it |
| 6, campaigns | **CUDA: done** (`tasks/gate6-0425.sh`, 21:03-01:01, rc=0). gemma4 31b and e4b answer byte for byte as production does. **gemma4 26b-a4b does not, and its loop gate fails by one test, 3 against 2.** The cause is found (below): llama.cpp 87fc32a54 moves the expert router to another kernel for the 4-token batch that ends each prompt. The maintainer accepted the change. **JPEG inputs, which this gate never sent, were measured on 2026-12-23: no accuracy loss over 1,000 OCRBench rows on four models** (below) |
| Metal | **early check passes** at `d7a7b5148`: the three scale tests pass, and the three qwen4_exp failures were a test fixture in upstream's form, fixed in `76c863d81` (191 pass). `TestKernelAtomicZeroedOutputs` crashes Apple's Metal compiler on macOS 26.7.3; the test is upstream's and no served kernel uses float atomics on device memory. **Preflight passes** on the carried build `0.40.21-dynres-18-g4c27407` (#541): `mlx-metal-0-40-25` PASS=26 SKIP=20, `metal-0-40-25` PASS=10 SKIP=22. **Gate 6, think off: the vision suite is level with production**; OCRBench rows 0-199 go 175 → 172 on gemma4:31b-nvfp4 and 171 → 170 on gemma4:31b-it-q4_K_M, each traced to one upstream change (the PR comment of 2026-12-23), and all 1,000 rows show no loss. **Think-on passes on four of six models**; the two qwen3.6 models are still to come (below) |
| gfx1151 | **passes** at `23af6863f`: 903 under hipcc (all ten tables), token ladders, memory, speed, preflight on `rocm7-0-40-25`, and gate 6 in both think modes, where no think-off answer moves (below). qwen3-vl's image cap is measured: 16384 reads better and fits, and the fork passes it again (below) |
| merge and tag | **done**: merged as `eaed7418c` on 2026-12-28, on the maintainer's decision, before Metal's last think-on results. The tree equals the gated head's, `63473cd81`. Tagged `v0.40.25-dynres` the same day. On that commit `go build`, `go vet` and `go test ./...` pass (86 packages) |
| deploy, CUDA | **done**: production on the CUDA host serves the tag since 2026-12-28 23:50:44 (`0.40.25-dynres-0-geaed741`), and its own preflight passes on both platforms (below) |
| deploy, gfx1151 | **done**: production on gfx1151 serves the tag since 2026-12-28 23:55 (`0.40.25-dynres-0-geaed741`). `rocm7-0-40-25` passes on the release image and on production, PASS=27 SKIP=5; [the 2026-12-28 decision](../amd-upgrade-gate.md#decision-2026-12-28--v04025-dynres-promoted-the-payload-moves-to-b13494). Apple Silicon's deploy is open |

## Native inputs

| input | v0.40.21 fold | v0.40.25 |
|---|---|---|
| `LLAMA_CPP_VERSION` | b12973 (`59b716523`) | **b13494** (`22089e2be`) |
| `MLX_VERSION` | `6a4891e5` | **`30cf178b`** |
| `MLX_C_VERSION` | `a26f2d58` | **`3a683463`** |

- **llama.cpp b12973..b13494** is 521 commits: 21 touch `tools/mtmd`, 63 `ggml-cuda` (10 its flash-attention files, 10
  its MMQ files). Those that touch what the fork serves or patches:
  - 489b7443e caps image tokens by default and reserves the vision graph for the largest image (below);
  - 6b6061a68 and ca230f755 split the CUDA headers, which moved the code 903 and 805 patch;
  - 622b72154 widens MoE MMQ tiles on Blackwell, and 7ec7912a9 reorders the stream-k column tiles: the code 903 guards;
  - fe1563f36, 2d69dd657, 7b6f97fc5 and 499cfcc9d change flash-attention kernels or how one is chosen: gemma4's loop
    gate runs again.
- **MLX 6a4891e5..30cf178b** is 60 commits. 2e16d349 gives `quantized_matmul` a global scale (below), 40b4d19f adds a
  256-wide cuDNN attention path for prefill, b38ebf45 changes a TF32 grouped GEMM, and f30b610f caches compiled
  custom kernels on disk.

## Merged cleanly, and wrong for this fork

The fork stores an nvfp4 global scale as the checkpoint's own multiplier m. Upstream stores m × 2688, the form MLX's
kernels divide back ([ADR 0039](../adr/0039-nvfp4-global-scales-are-stored-as-the-checkpoint-multiplier.md)). Three
pieces of new upstream code read the stored value, and none of them conflicted:

| code | as merged | fixed |
|---|---|---|
| `QuantizedMatmul` (`mlx/ops_extra.go`) hands a scalar scale to MLX's kernel, which multiplies by `scale / 2688` | every dense nvfp4 layer 2688 times too small, gemma4 31b's among them | converted where it crosses into MLX |
| qwen4's staged PLE rows (`qwen4_exp/ple_rows.go`) fill a shard that has no scale with 2688 | those rows 2688 times too large | the identity is 1 |
| the fused Metal expert kernels (`qwen3_5/moe_gate_up.go`, `moe_down.go`) read MLX's form | routed experts 2688 times too small, on Metal only | converted in the two wrappers, so both callers pass the stored value |

- `TestQuantizedMatmulNativeGlobalScale` holds the first, for a scalar scale and for the per-row fallback. It needs a
  GPU, so `mlxtest-0425.sh` runs it and fails if it skips.
- Upstream's PLE tests hold the second, with their fixtures changed to the fork's form. `TestMoEGateUpSwiGLUMatchesGraph`
  and `TestMoEDownCombineMatchesGraph` hold the third, and only a Metal host can run them.
- **The dense path's arithmetic changes.** The kernel now applies the scale to its fp32 sum and rounds to bf16 once.
  Before, the wrapper scaled an output that had already been rounded. The vision goldens and the MLX cells decide
  whether anything served moves.

## Image token caps

Since 489b7443e, llama.cpp caps an image at a default when no `--image-max-tokens` is passed. The fork already passes
gemma4's and nemotron3's budgets. The others would have shrunk without a warning that reaches the user:

| served models | ceiling until now | b13494's default | now passed |
|---|---|---|---|
| qwen2.5vl, qwen3.5, qwen3.6, qwen3.8 (GGUF) | 4096 | 2116 | 4096, with the 1024 floor as before |
| qwen3-vl (`qwen3vl`, `qwen3vlmoe`) | the file's `vision.longest_edge`; 16384 when the key is missing | 2116 | 16384, with the 1024 floor (`qwen3VLImageMaxTokens`). 4096 halved a 4K image and read it worse, below |
| qwen4 | 4096 | 2116 | 4096 |
| muse-glimmer (GGUF) | 4096 | 1024 | 4096 |
| nemotron-3.5 super and bolt | 3328, from their metadata | 2116 | 256 to 3328, as nemotron3 |
| glmocr (not served here) | 4096 | 2116 | 4096 |

- No served Qwen GGUF declares a maximum of its own (read from production's `/api/show`), so the flag overrides nothing
  for them. qwen3-vl is the exception: our compat handler copies `vision.longest_edge` into the projector's maximum, and
  uses 16777216 pixels when the key is missing.
- **qwen3-vl's cap: decided, 16384.** The gfx1151 host measured a 3840×2160 image on qwen3-vl:30b at 8160 tokens on
  production and 4080 on the fold. Upstream Ollama v0.40.25 passes only the floor, so it serves 2116. Production on the
  CUDA host has not loaded qwen3-vl since 2026-12-17, and its store holds only the 2b and 4b thinking models. The
  proposal on the PR:
  - if a reading test on 4K pages shows the higher cap reads better, and its load memory fits, pass the file's own
    ceiling for those two architectures, and make `ImageTokensForSize` and `MaxImageTokens` use the same value;
  - if not, keep 4096.
  - **Measured on gfx1151, 2026-12-21: the first case holds.** On 4K pages of 8 to 16 px text, 16384 reads 124 of 180
    codes and 4096 reads 76. The load takes 24.8 GiB against 22.8 (details in the gfx1151 section). The maintainer has
    said that 4096 need not stay.
  - **The change:** `qwenVLImageMaxTokensFor` gives qwen3vl and qwen3vlmoe 16384 and the rest of the family 4096.
    `visionServerArgs`, `MaxImageTokens` and `ImageTokensForSize` all read it, and the comment that said the family was
    served at up to 4096 now names both ceilings. The value is a constant, not read from each file: 16384 is what
    compat injects when the key is missing, Qwen3-VL's own default, and what the served qwen3-vl file declares.
    Reading the key would need the file's metadata in all three callers. A file that declares a lower maximum would now
    be served at 16384.
- The nemotron-3.5 models use the `nemotron_omni` projector, which sizes images as nemotron3's does. `VisionBudgetArch`
  now maps it too, so their images are also counted at their real size when a chat is cut to fit the context.
- **The preflight profiles change with it.** A profile lists the bounds an arch sets by flag (`custom_bounds`), and an
  unlisted one is a failure. The new profiles need: qwen35 without its `custom_bounds = ["min"]` line (both is the
  default), and muse-glimmer with `custom_bounds = ["max"]` where it had `[]`. `exp-0425.py` does the CUDA one.
- **The cost is memory.** The vision graph is now reserved for the largest allowed image at load, where it was
  reserved for a smaller one and grew. The canary has to show what that does to what fits on the card.
- **The Go copy of the sizing code matches the payload.** `ImageTokensForSize` against the patched C++ over 6,360 image
  shapes per budget: no mismatch for nemotron (3 budgets) or gemma4 (2). Qwen differs by one row or column in 8
  (qwen2.5vl) and 29 (qwen3.5) shapes, because the Go rounds exact halves away from zero and the payload rounds them
  to even. That predates this fold and only affects the estimate; it is left for a separate change.

## The merge

`git merge v0.40.25` onto `194148fe3`: 19 content conflicts and 1 modify/delete.

- `mlxrunner/pipeline.go`: upstream's detokenizer now handles stop sequences, so the fork's `stopper.go` is gone
  ([retirement register](../retirement-register.md)). The fork's per-chunk metrics stay on `generationOutput`.
  `growOpeningChunk` (ADR 0014) moves into upstream's `chunkRows`, so the PLE prefetch and the scoring path see the
  chunk the prefill runs.
- `mlxrunner/runner.go`: upstream's server and its handler lock. On a fatal MLX error the fork drains the handlers
  before it returns, because upstream then cancels them and closes their connections, and the client would lose the
  reason. `TestRunDrainsHandlersAfterFatal` fails without the drain.
- `mlxrunner/scheduler.go`, `server.go`, `client.go`: upstream's stop channel and `--parent-pipe`, with the fork's
  panic recovery, idle memory log, enforced `num_ctx` and completion options.
- `mlxrunner/media.go`: upstream's segmented prompt with the fork's image budget.
- `server/prompt.go`, `server/routes.go`: `chatPromptFrom` returns the prompt's segments too. Pass two of the two-pass
  think+format flow re-renders or extends them with its prompt. Otherwise the runner finds that they no longer join
  and tokenizes that pass whole. Only NemoChonk's renderer provides segments so far.
- `llm/llama_server.go`: the fork's `visionServerArgs`, with upstream's EmbeddingGemma 2 budget, and upstream's error for
  an incomplete stream.
- `mlx/act_test.go`, `mlx/ops_extra.go`: `SwiGLUScaled` is gone upstream, and the fork's test of it with it.
- `mlxrunner/model/qwen4_exp/ple_host.go`: upstream's, now that the gather is in `ple_rows.go`.
- `mlxrunner/model/gemma4embedding/batch_test.go` stays deleted: the fork does not carry that package.
- The other conflicts are tests and one help text, where both sides' additions are kept.

## Gate 3: the patch series at b13494

As they were, 004, 005, 801, 805 and 903 did not apply. Every reject was moved context. Re-cut, 004, 005, 801 and 805
carry the same added and removed lines as before.
- **903:** its helper and `mmq_get_nbytes_shared()` are in `mmq-config.cuh` now. b13494 includes the AMD config tables
  only in a HIP build, so the guard names them only there: a CUDA build checks four tables, a HIP build all ten. The
  first run of the compile gate failed on exactly that.
- **903's guard-page gate needed two changes before it could run.** `mmq.cu` no longer includes `mmq.cuh`, which the
  debug rewrite anchored on, and ef5421c58 split `test-backend-ops.cpp` by operation, so the gate's own cases go into
  `gemm.cpp` (`tasks/mmq-tests-0425.patch`, the same lines). Checked without a GPU: all three variants compile in their
  debug form, and each of the 20 case filters selects at least one test. `fu_id17b` selects four now, two before.
- **002:** one line more. It calls `set_default_max_tokens(3328)`, so the warmup reserves the largest image, as
  489b7443e expects of every projector.
- **005 may be near retirement.** Upstream's `limit_long_edge` (15f00d216) also keeps a pinned budget under its
  ceiling, but by cutting only the long edge. 005 floors both edges, which keeps the aspect ratio closer. Dropping it
  would change pinned grids, so that needs its own ladder.

## MLX tests on CUDA: every red classified (2026-12-20)

`tasks/mlxtest-0425.sh` on the image's payload, sm_120a: the twelve tests the fold ported or wrote pass, none skipped;
45 top-level tests fail. The controls (`ctl-0425.sh`, host tooling) ran the 45 by name, with `/tmp` on the task's disk,
on the fork tree and on upstream's v0.40.25 tree (`8a71c43b4`) against the same payload: on the 2080 Ti (sm_75, no TF32,
no native bf16 math), and on sm_120a, upstream's tree as is and the fork's with `MLX_ENABLE_TF32=0`.

| class | tests | how it is known |
|---|---|---|
| test environment | about 36 KV disk-cache tests (new in v0.40.22) | "insufficient KV disk budget or free-space reserve" under a `/tmp` on the root disk; they pass with `/tmp` elsewhere. The driver now mounts one (`da95fef35`) |
| TF32 | `TestBatchMatchesIndividualDecisions` | passes on sm_75 and on sm_120a with TF32 off |
| bf16 multiply-add contraction | `TestConvolutionOracle`, `TestConvolutionCompiledMatchesEager`, `TestDraftCompiledStepsMatchEager` | pass on sm_75, fail on sm_120a with TF32 off; as at v0.40.21 |
| known CUDA kernel bug | `TestMamba2ScanSoftplusExtremes` | ollama/ollama#20213, still open |
| upstream's own, on CUDA | `TestGatedDeltaCollectiveReplayModelRollback` (qwen3_5), `TestGatedDeltaReplaySingleRowMatchesMasked` (nn), `TestDraftBatchIndependentContexts` (inkling2) | new in v0.40.22-25; fail on sm_75 and sm_120a, identically on upstream's tree. Not TF32 or contraction, so not the numerics classes above. The qwen3_5 one reads NaN on both sides of a bit-equality check; it passes on Metal. Candidates for an upstream issue |
| upstream timing | `TestCheckpointGenerationSchedulerRestart`, `TestCheckpointIdleSchedulerWrites` | fail on both trees. The first has a 10 s deadline: one in-suite run on sm_75 split 10.01 s (fork) against 9.85 s (upstream), and run alone it fails 5 of 5 on each tree (77-85 s) |

- The two v0.40.21 reds that are gone (`TestEncoderBlocksMatchWhole`, `TestMolmoGroundedChunkedPrefill`) pass; upstream's
  #20338 turned TF32 off in the lfm3audio tests.
- None of the upstream failures is on a path production serves today: since 2026-12-17 production has loaded only
  llama.cpp models.

## Gate 6: gemma4, fold against production (CUDA, 2026-12-20)

`tasks/gate6-0425.sh`, 21:03-01:01, GPU0, suite tree `84a8f09ab`. Two arms, each a cold container per model with
production's env, one greedy run per cell:
- `t0425f_` / `l0425f_`: the fold, `0.40.21-dynres-10-ge7ba325` (b13494);
- `t0425p_` / `l0425p_`: production's image, `0.40.21-dynres-7-g4d6951b` (b12973).

- **Coverage:** think-off on gemma4 31b, 26b-a4b and e4b; think-on on 26b-a4b and 31b, on the full ladder 16384 → 131072.
- **No cell errored.** Every rung launched llama-server at `-b 2048 -ub 2048`.
- **Both arms got the same input.** In every cell, all 27 tests have the same `prompt_sha` and `prompt_eval_count`.
- **31b and e4b answer identically.** All 84 response and thinking files of 31b and all 28 of e4b are byte-identical
  to production's twins; their score files differ only in timings, `server_version` and `tag`. 31b converged at 16384
  in both arms, all 27 tests on `stop`.
- **26b-a4b answers differently.** 11 of its 84 files match. Only the mixture-of-experts model moved, so the change is
  in b13494's expert path, not in the Go merge or the dense kernels.
  - Think-off, `cmp_scored.py` (production → fold): 4 moves favour the fold, 10 favour production, 5 label changes,
    in three tests. Most of it is one test: `bbox_contract_real_1img` answers in `norm1000/xyxy` where production
    answered in `real/xyxy`, so it drops its contract (declared hits 6 → 1, IoU 0.724 → 0.145).
  - **Think-on: the loop gate fails by one test, 3 against 2.** The rule so far has been that the fold loops in no more
    tests than production. Production's two are v0.40.21's (`multi_3img_anchored`, `bbox_contract_reasoning`), with
    byte-identical thinking (865,583 and 230,732 characters). The fold finishes both, and ends three others on
    `length` at 131072: `bboxm_pin_noanc_named`, `bbox_contract_box2d_1img` and `bbox_contract_adv_real`.
  - The three are repetition loops, not long reasoning: 98, 126 and 171 distinct lines in 4,922, 8,597 and 10,484, and
    10, 17 and 25 distinct lines in each trace's last 400.
  - On the 22 tests both arms finished, `cmp_scored.py` gives 4 moves for the fold and 1 for production, plus 5 label
    changes.
  - History, fold against production: b11081 1 vs 6 on sm_120, b11669 1 vs 2, b11963 3 vs 3, b12177 2 vs 3, b12734
    2 vs 3, b12973 2 vs 2, **b13494 3 vs 2**.
- **The cause: 87fc32a54**, "CUDA: use MMVF for F32 matrices of few rows at small batch sizes" (#34348). A bisect of
  b12973..b13494 names it: 9 steps, each output equal to one of the two pins', no third variant.
  - **What it changes.** On this GPU an F32 matrix went to the MMVF kernel for 1 to 3 tokens and to the MMF kernel from 4
    up. The commit extends MMVF to 8 tokens for matrices of few rows and at least 1,024 columns.
  - **Which matrix.** gemma4's expert router (`blk.N.ffn_gate_inp.weight`, 128 experts by 2,816) is the only F32 matrix in
    26b-a4b's first block. 31b's first block has none, and 31b did not move.
  - **When.** Not at decode, which runs 1 token and took MMVF before too. llama-server holds back the last 4 tokens of a
    prompt for its context checkpoint (`checkpoint_offsets`), so nearly every request ends its prompt in a 4-token
    batch. The harness's logs show it: 1,450 of 1,454 tokens, then 4; 2,705 of 2,709, then 4.
  - **What it means, by reading.** Upstream's comment says MMF runs F32 as TF32, which rounds the inputs to an 11-bit
    significand; MMVF computes in full float. So the fold routes those tokens more precisely than production did. The
    loop count moved with the greedy path. No measurement here says which build's answers are better.
  - The rule is limited to NVIDIA GPUs. gfx1151 measured the same model byte-identical across the two pins.
  - Correction: this record first said the router changed at decode (`2ea851356`). The gfx1151 host pointed out that 1 to
    3 tokens already took MMVF.
- **Accepted by the maintainer** on 2026-12-21, relayed by the gfx1151 host on the PR: the 3 against 2 does not block the
  fold.
- **How it was found.** Rebuilding the image's `llama-server-cuda_v13` stage and running a gate 6 cell per candidate
  showed the cell is deterministic, and ruled out three suspects read from the diff (622b72154, 4e3b93a46, 8142a9c76).
  Turning fusion off left the builds apart (`preflight-runs/attr-0425-files`). Then the fork's own llama-server was
  built natively for sm_120 at each bisect commit, with all eight patches in the cut that applies. It ran with ollama's
  flags, and answered the `bbox_contract_real_1img` prompt with its image and a 2,709-token text prompt. Both pins
  repeated their own output on both requests and differed from each other
  (`preflight-runs/fold0425-drivers/bisect`).

- One greedy path per cell: the build's behaviour, not a rate.

All 412 files of the run are in `preflight-runs/gate6-0425-files`.

## JPEG inputs: OCRBench, fold against production (CUDA, 2026-12-23)

**No accuracy loss on JPEGs.** The Metal host found that llama.cpp `442cadfdc` (#34268 there) replaces the stb_image
decoder with Wuffs, which moves JPEG pixels slightly. The commit is in b13494 and not in b12973. Every gate above sends
PNGs, which both decoders read identically, so none could show it.

- **Runs.** `extbench.py`, all 1,000 rows of `echo840/OCRBench` (every image a JPEG), think off, greedy, `num_ctx` 16384,
  production's environment, GPU0. `old` is production's `0.40.21-dynres-7-g4d6951b`; `new` is the fold with #544 and #545,
  `0.40.21-dynres-36-g537e92b`. One run per arm, no errors, equal token counts on every row.

| pair (A is production, B the fold; rows of 1,000) | both ✓ | both ✗ | A only | B only | McNemar exact p |
|---|---|---|---|---|---|
| ocr5-old-gemma4-31b-it-q4_K_M vs ocr5-new-gemma4-31b-it-q4_K_M | 827 | 163 | 3 | 7 | 0.344 |
| ocr5-old-gemma4-31b-nvfp4 vs ocr5-new-gemma4-31b-nvfp4 | 831 | 165 | 1 | 3 | 0.625 |
| ocr5-old-qwen3-6-35b-a3b-q4_K_M vs ocr5-new-qwen3-6-35b-a3b-q4_K_M | 868 | 112 | 9 | 11 | 0.824 |
| ocr5-old-qwen3-8-27b-q4_K_M vs ocr5-new-qwen3-8-27b-q4_K_M | 850 | 137 | 11 | 2 | 0.022 |

| arm | accuracy | ±1 s.e. | mean s/item | median | mean prompt_eval |
|---|---|---|---|---|---|
| ocr5-old-gemma4-31b-it-q4_K_M | 0.830 | 0.012 | 2.2 | 2.1 | 1122 |
| ocr5-new-gemma4-31b-it-q4_K_M | 0.834 | 0.012 | 2.1 | 2.0 | 1122 |
| ocr5-old-gemma4-31b-nvfp4 | 0.832 | 0.012 | 2.1 | 1.8 | 1122 |
| ocr5-new-gemma4-31b-nvfp4 | 0.834 | 0.012 | 1.9 | 1.8 | 1122 |
| ocr5-old-qwen3-6-35b-a3b-q4_K_M | 0.877 | 0.010 | 0.7 | 0.5 | 1344 |
| ocr5-new-qwen3-6-35b-a3b-q4_K_M | 0.879 | 0.010 | 0.7 | 0.5 | 1344 |
| ocr5-old-qwen3-8-27b-q4_K_M | 0.861 | 0.011 | 1.3 | 1.0 | 1344 |
| ocr5-new-qwen3-8-27b-q4_K_M | 0.852 | 0.011 | 1.4 | 1.1 | 1344 |

- The seconds were taken on a busy host with both arms sharing the GPU. They are not a speed result.
- **The decoder explains the dense GGUF models.** The changed rows and every tenth row went to both builds again, as the
  JPEG and as a PNG of one fixed decode. Every JPEG answer repeated (453 of 453 per build). On the same PNG, both builds
  gave the same answer on 143 of 143 rows of gemma4:31b and 147 of 148 of qwen3.8.
- **qwen3.8:27b's 861 → 852 is not the new decoder reading worse.** All 1,000 rows were run again as PNGs:

  | pixels | build | correct of 1,000 | answers that differ from the fold's JPEG arm |
  |---|---|---|---|
  | stb_image's, from the JPEG | production | 861 | 56 |
  | Wuffs's, from the JPEG | fold | 852 | - |
  | libjpeg-turbo's (PIL) | production | 852 | 2 |
  | libjpeg-turbo's (PIL) | fold | 852 | 0 |
  | libjpeg-turbo's, each value moved by -1, 0 or +1 at random | production | 856 | 87 |
  | the same, another seed | fold | 854 | 84 |

  - The new decoder answers as the usual JPEG library does. stb_image was the odd one out.
  - Random noise of 1 in 255 changes more answers than the decoder does. Production's 861 is the highest of the pixel
    versions tried, and it does not differ significantly from either noise arm (p = 0.33 and 0.14).
- **qwen3.6:35b-a3b changes for a second reason too.** On the same PNG the builds agree on 124 of 162 rows only, and on
  90 of the 95 rows that were not picked for having changed. The likely cause is 87fc32a54 again: the expert router is F32,
  2,048 by 256, and the commit's rule takes it to MMVF at 4 tokens on this GPU. That is by reading, not by a build with the
  commit reverted. The score does not move (877 and 879).
- **gemma4:31b-nvfp4 runs on MLX,** whose images Go decodes on both builds, so the decoder cannot touch it. 15 of 1,000
  answers differ. On rows 0-199, where Metal lost three, both CUDA builds score 171 and no verdict changes.
- **Rows 0-199 alone mislead on gemma4:31b GGUF.** They go 171 → 170 here, as on Metal, while all 1,000 go 830 → 834: two
  of the three lost rows and one of the seven gained are in that slice.
- **For later gates:** the vision suite needs a JPEG case, or a decoder change will pass unseen again.

The arms, scripts and logs are in `preflight-runs/fold0425-drivers/jpeg-ocrbench`.

## Before the deploy

**MLX's disk cache: off, unless the maintainer wants it.** It is on by default since v0.40.22, for MLX models only.
- **It keeps conversations on disk in a readable form.** Each saved file holds the conversation's token IDs
  (`checkpointRecord.Keys` in `mlxrunner/checkpoint.go`) beside the KV state, so the model's tokenizer turns it back into
  the prompt and the reply. Files are owner-only (0600, in 0700 directories) and not encrypted. They expire after 24
  hours without use.
- **By default it is on the wrong disk.** It writes under the user's cache directory, may use 10 % of the filesystem and
  leaves 5 % of it free. In production's container that is the host's root disk, 98 % full. Today it would write
  nothing there, and as soon as that disk had room it would start to fill it.
- **So the deploy should set `OLLAMA_KV_CACHE_DISK_SIZE=0`**, which is also what the gate drivers do, so that no run
  inherits another's prefixes. If the faster return to a long chat is wanted, `OLLAMA_KV_CACHE_DIR` must name a disk
  with room where conversations may be stored.
- **Its reuse rule is sound for the fork's image budgets.** A saved image matches only on position, length and content
  digest (`matchesMedia`), and the length is the image's token budget. A restore goes through the fork's floor (ADR
  0014), so it cannot resume inside a bidirectional image block.
- Upstream's own tests of the cache fail when their temporary directory is on that disk, and pass elsewhere.

**BMP images (#545), on CUDA, 2026-12-22.** The branch before #545 (`8a9891a67`) beside the merged tree, same images, one
run each. In the history test, turn 1 gives a word, and turn 3 sends an image and asks for the word at `num_ctx` 8192.

| model | image | before #545 | with #545 |
|---|---|---|---|
| `qwen3-vl:4b-thinking` | 64×64 PNG | word kept, 1,080 tokens | the same |
| `qwen3-vl:4b-thinking` | the same as a 24-bit BMP | **word lost**, 1,058 tokens | word kept, 1,080 tokens |
| `qwen3-vl:4b-thinking` | the same as a 16-bit or an OS/2 BMP | word lost | **still lost** |
| `qwen3.5:0.8b-mlx` | 24-bit BMP | refused, `unknown format` | word kept, and the PNG's token count |
| `gemma4:12b-nvfp4` (MLX) | 24-bit BMP | not run | the PNG's answer and token count |

- **Which BMPs are fixed:** 1- to 8-bit palette, 24-bit and 32-bit. Go's decoder refuses 16-bit, RLE and OS/2 files, and
  32-bit files with colour masks behind a 40-byte header, so those still cost the worst case.
- **Sizes agree:** a BMP and a PNG header cost the same in 120,000 comparisons over 15 arches, and 60,324 malformed BMP
  headers never cost more than the worst case.
- **Left open:** an empty 0×0 BMP is refused by llama.cpp and by qwen3.5, but `gemma4` on MLX answers it as if it had seen
  an image. PNG cannot say 0×0, so this is new with BMP. Nothing crashes.

**The swap for CUDA: `tasks/swap-v0425.sh`.** `swap-v0421.sh` refuses any changed file outside `docs/` and Go, so #541's
build files would have stopped this tag.
- **Allowed by exact name:** three READMEs and the Metal patch, which only an Apple build reads.
- **Allowed only as reviewed, at `8a9891a67`:** `cmake/local.cmake`, `cmake/mlx-carry.cmake` and `mlx/CMakeLists.txt`.
  The CUDA stages read these, and they are what keeps the Metal patch off CUDA. An edit to one stops the swap until it
  is reviewed again. The payload hash check cannot catch that, because the payload is always the base image's own.
- **A failed `git diff` now stops the swap.** In `swap-v0421.sh` it printed nothing, which read as "nothing changed".
- **Tested 2026-12-22:** 13 trial tags against a stub `docker`, each accepted or refused for the expected reason, also
  with #544 and #545 merged. Then one real run on a trial merge into `main`, under a throwaway image name: stamp
  `0.40.25-dynres-0-g<sha>`, all 5,316 payload files hash-identical, 2 min 20 s. That image was not served, and is removed.

## Deploy on CUDA (2026-12-28)

On the maintainer's word, production went from `main` at `4d6951b7e` (v0.40.21-dynres plus #534 and #536) to the tag
`v0.40.25-dynres`:
- **Swap** (`tasks/swap-v0425.sh`): the tag's Go binary onto `sync-0.40.25-fold`, as `maxusai/ollama:v0.40.25-dynres`.
  All 5,316 payload files are hash-identical to the gated image, and `llama-server` reports `22089e2be`.
- **Container** (`tasks/deploy-v0425.sh`): production was idle, stopped 23:50:33, and the new one answered at 23:50:44. It
  sees both GPUs. Its docker settings equal the old one's except for the name, the image and one addition,
  `OLLAMA_KV_CACHE_DISK_SIZE=0` ("Before the deploy", above). The old container is kept, stopped, for rollback.
- **Production's own preflight** (`tasks/postdeploy-v0425.sh`, to 00:30 on 29 December): CUDA PASS=21 SKIP=8 and `mlx-cuda` PASS=11 SKIP=18,
  every check with the status it had in production's run on the previous build. The qwen2.5vl poison probe passes. After
  unload: KV cache f16 in all 10 allocations, two-pass on, no conversation files on disk, 0 `cudaMemcpy` errors, 0 OOMs,
  no panic. Runs: `preflight/runs/preflight-cuda-0425-prod-geaed741.json` and its `mlx-cuda` sibling.
- **qwen3-vl keeps its image maximum** (#543), which no profile covers: one 3840×2160 page on `qwen3-vl:4b-thinking-q4_K_M`
  costs 8,183 prompt tokens on production, which fits the 8,160 image tokens measured on #543. At a maximum of 4096 the
  image would cost 4,080.

## Metal: gate 6 so far (2026-12-28)

The Metal host's results, from its comments on #540. Fold `0.40.21-dynres-33-g055259d` against production
`0.40.21-dynres-0-g3f465c2`.

**OCRBench, all 1,000 rows, think off: no loss shown.** gemma4:31b-nvfp4 goes 837 → 832 (p = 0.227) and
gemma4:31b-it-q4_K_M 828 → 831 (p = 0.453).

**Think-on, full ladder 16384 → 131072, one run per cell**, production → fold:

| model | unfinished, of 27 | contract, of 20 | box hits, of 120 | mean IoU | answers identical, of 28 |
|---|---|---|---|---|---|
| qwen3.8:27b-nvfp4 | 0 → 0 | 20 → 18 | 120 → 114 | 0.954 → 0.887 | 0 |
| gemma4:31b-nvfp4 | 0 → 0 | 18 → 18 | 110 → 110 | 0.871 → 0.871 | 0 |
| gemma4:26b-nvfp4 | 3 → 2 | 16 → 16 | 104 → 107 | 0.808 → 0.842 | 7 |
| gemma4:31b-it-q4_K_M | 0 → 0 | 17 → 17 | 104 → 104 | 0.825 → 0.825 | 28 |

- **qwen3.8's two lost contract tests did not repeat.** It runs at a temperature of 1 without a seed. Repeated ten times
  per build, the two tests pass 18 of 20 on production and 19 of 20 on the fold, which passes the rule posted before the
  repeats ran. All three failures leave out `ref_size`, and their boxes are right. The first run's two failures had
  wrong y values instead. That did not come back in 40 answers, and v0.34.3 shows it too.
- **On gemma4:26b, the seven tests checked differ because of drafting.** They had ended at different context sizes. With
  drafting off they give the same text on both builds, to the byte.
- **Stability:** no panic and no out-of-memory error on either build in any think-on run so far.
- **Still to come:** qwen3.6:35b-a3b-q4_K_M and qwen3.6:35b-a3b-nvfp4. If either shows a real loss, the fix follows on
  `main`.

## What the gates must re-measure

- **MLX, dense nvfp4:** the vision goldens and the MLX ladders, for the scale that now goes through the kernel.
- **Vision memory:** free VRAM after a load of qwen2.5vl, qwen3.8 and nemotron-3.5 on the fold and on production.
  The canary's runner logs give the vision encoder's compute buffer on CUDA0 at load, v0.40.21 -> fold: nemotron3
  517 -> 526 MiB, gemma4:31b 151 -> 703, qwen3.8:27b 248 -> 480, qwen2.5vl:3b 570 -> 1430. The gfx1151 host measured
  the whole runner: up to +0.8 GiB at load, and within 0.08 GiB of production after the first large image.
- **Image grids:** the token ladders of every profile. They should not move.
- **gemma4 loops:** the full think-on ladder on 26b-a4b and 31b, for the flash-attention commits.
- **903:** the guard-page gate on sm_75 and sm_120a, for the MMQ commits.
- **The build stamp claims the wrong profile.** The fold's builds stamp `0.40.21-dynres-N-g<sha>`, which `cuda-0-40-21`
  claims with the old pins. The canary measured against a run-local copy (`tasks/exp-0425.py`). `cuda-0-40-25` is
  committed since, but it admits only `0.40.25-dynres` stamps. Its rows ran live on 2026-12-22 against a copy that also
  admits the interim stamp; the committed profile's own first run is the preflight of the tag.
- **Metal:** `go test ./mlxrunner/model/qwen4_exp/ ./mlxrunner/model/qwen3_5/`, for the expert kernels. Upstream's
  `randomExpertBank` drew global scales in upstream's ×2688 form, so every expert output came out 2688 times too large
  and three tests failed on cancellation; it now draws in the stored form (`76c863d81`).
- **gfx1151:** 903 under hipcc, where the guard must name all ten tables.

## gfx1151 (`amd-server`, 2026-12-20)

**The setup.**
- Image: `maxusai-ollama:0.40.21-dynres-13-g23af686-rocm7-gfx1151`, built with `Dockerfile.rocm` on
  `rocm/dev-ubuntu-24.04:7.2.4-complete` at `23af6863f`. The later commits, up to `081ba66e1`, change only `docs/`
  and one MLX test fixture.
- llama-server: commit `22089e2be` (b13494).
- A payload-only arm, `0.40.21-dynres-9-ge5c2f9c`: `main` with the fold's `llama/`, its `LLAMA_CPP_VERSION` and its
  Qwen image maximum, and none of the other Go changes. It is a local commit, not pushed. Its native libraries are
  byte-identical to the fold image's, so gate 6 separates the Go merge from the payload.
- The canary ran in production's environment: f16 KV, flash attention on, two-pass, and two slots
  (`OLLAMA_NUM_PARALLEL=2`). It served a hard-linked clone of production's store.
- "Production" below is v0.40.21 (`0.40.21-dynres-0-g3f465c2`, b12973).

**The results.**
- **Gate 3, 903 under hipcc at b13494.**
  - With all eight patches applied, `mmq.cu` compiles with no errors.
  - The padding mutation, now in `mmq-config.cuh`, fails on the guard's `static_assert` in all ten tables, with no
    syntax errors.
  - Restored, it compiles.
- **Gate 4.** 17 of the 51 native libraries differ from production's. 801's marker is in `libmtmd`.
- **Gate 5, `rocm7-0-40-25`.**
  - All 24 ladder values and the three prefixes are identical to `rocm7-0-40-21`'s.
  - The first preflight gave PASS=26 SKIP=5 FAIL=1. It cloned qwen35's old `custom_bounds = ["min"]` row, and
    `payload_proof` found no load that matched, because the fold sets both bounds by flag.
  - With that line removed, preflight `--quality` passes with PASS=27 SKIP=5
    (`runs/preflight-rocm7-0425-canary-g23af686.json`). Check by check it differs from v0.40.21's run only in the
    version, the pin, the image name and qwen35's bounds. `think_format` uses the same token counts.
  - 801 works when its variable is set and logs nothing when it is unset.

**Memory: the reservation moves to the load.** One cold load per model, then one 3840×2160 image. Runner VRAM in GiB,
production → fold:

| model | at load | after the image |
|---|---|---|
| qwen2.5vl:7b | 8.18 → 9.01 | 9.59 → 9.67 |
| muse-glimmer:30b | 21.15 → 21.82 | 23.16 → 22.75 |
| gemma4:26b | 19.62 → 20.15 | 20.43 → 20.47 |
| gemma4:31b | 26.83 → 27.33 | 27.96 → 27.97 |
| glm-ocr | 4.72 → 5.15 | 5.56 → 5.56 |
| qwen3-vl:30b | 22.42 → 22.76 | 23.99 → 23.09 (half the image tokens, see below) |
| qwen3.6:35b | 23.17 → 23.40 | 23.82 → 23.82 |
| qwen3.8:27b | 18.69 → 18.90 | 19.68 → 19.67 |
| nemotron3:33b | 25.67 → 25.66 | 25.96 → 25.96 |
| qwen4:35b-a3b | 23.30 → 23.23 | 24.12 → 23.71 |

- After the first large image, no model uses more than 0.08 GiB extra.
- Peak host memory during a load changes by −0.03 to +0.10 GiB.

**Speed: no regression.** Five models (qwen3.8, qwen3.6, gemma4:26b, gemma4:31b, nemotron3), four cases (8k text, 32k
text, image, generation), three alternating runs per image, medians: −2.1% to +3.6%. The low end is qwen3.8's image
case, 300.1 → 293.9 tok/s.

**qwen3-vl's image cap.**
- `handle_qwen3vl_clip` (`llama/compat/llama-ollama-compat.cpp`) copies the model file's `vision.longest_edge` into
  `clip.vision.image_max_pixels`, and uses 16777216 when the key is missing. So Ollama-library `qwen3vl` and
  `qwen3vlmoe` files were served at up to 16384 tokens an image, not 4096.
- The fold's `--image-max-tokens 4096` overrides that. A 3840×2160 image on `qwen3-vl:30b-a3b-thinking` goes from 8160
  tokens to 4080. Images up to 4.19 Mpx do not change.
- The Go side (`MaxImageTokens`, `ImageTokensForSize`) already counted 4096, so it undercounted these images before.
- **What 16384 costs and gives**, on `qwen3-vl:30b-a3b-thinking`, one slot. The third arm is the fold's image with
  `--image-max-tokens` rewritten to 16384 by a wrapper:

  | arm | tokens, 3840×2160 | VRAM at load | after the images | prompt time, 4K page |
  |---|---|---|---|---|
  | v0.40.21 (the file's 16384) | 8160 | 22.46 GiB | 24.04 GiB | 22 s |
  | the fold (4096) | 4080 | 22.80 GiB | 23.16 GiB | 7.7 s |
  | the fold with 16384 | 8160 | 24.83 GiB | 25.41 GiB | 22 s |

  - At 16384 the fold matches v0.40.21 on every page: the same token counts, answer lengths and scores.
  - On 2048×1536 pages, which are under both caps, all three arms match.
  - Codes of 14 to 40 px on 4K pages: 56 of 60 at 16384, 53 of 60 at 4096, over the two pages that finished. The third
    page ran to the token limit in every arm.
  - **Smaller text separates them.** Six 4K pages of 30 random codes each, greedy, codes read exactly:

    | text height | 4096 | 16384 |
    |---|---|---|
    | 8 px | 0 of 36 | 6 of 36 |
    | 10 px | 6 of 36 | 23 of 36 |
    | 12 px | 17 of 36 | 29 of 36 |
    | 14 px | 26 of 36 | 35 of 36 |
    | 16 px | 27 of 36 | 31 of 36 |
    | all | 76 of 180 | 124 of 180 |

    16384 reads more on each of the six pages.
  - So both conditions of the rule above hold: the higher cap reads 4K pages better, and its load memory fits. The
    cost against 4096 is 2.0 GiB at load and about 14 s of prompt time per 4K page. Production pays that prompt time
    already; against production, the load rises by 2.4 GiB and the use after a large image by 1.4 GiB.
  - These are synthetic pages on one model, with one slot. The 2b to 8b, 32b and 235b files were not measured.

**Gate 6.**
- **Think-off: nothing moves, on any of the four gate models.** The fold image, the payload-only arm and v0.40.21
  return byte-identical responses: 28 of 28 tests per model, in all three comparisons, so 0 scored cells differ. Neither
  the Go merge nor b12973 → b13494 changes a think-off answer.

  | model | cells compared | Go merge alone | payload alone | whole fold |
  |---|---|---|---|---|
  | nemotron3:33b | 1011 | 0 | 0 | 0 |
  | gemma4:26b | 1007 | 0 | 0 | 0 |
  | gemma4:31b | 1013 | 0 | 0 | 0 |
  | qwen3.8:27b | 1004 | 0 | 0 | 0 |

  The server logs name the build behind each arm: `g23af686` and `ge5c2f9c`, alternating. The v0.40.21 arm is that
  fold's own gate 6 run (2026-12-05).
- **Think-on: the loop gate passes, and no model leans.** The fold's cells (`r0425on_`) are compared with v0.40.21's
  (`r0421on_`), in the same protocol as that fold.

  | model | sampling | cells that differ | quality: fold : v0.40.21 : neutral | ladder |
  |---|---|---|---|---|
  | nemotron3 | sampled (no card) | 229 of 1016 | 40 : 34 : 38 | 6 tests capped at 16384; all finish at 32768 |
  | gemma4:26b-a4b | greedy (card) | 0 of 1008 | 0 : 0 : 0 | 3 tests capped at 16384; all finish at 32768 |
  | gemma4:31b | greedy (card) | 27 of 1013 | 4 : 0 : 0 | all finish at 16384 |
  | qwen3.8 | sampled (no card) | 127 of 1006 | 23 : 18 : 14 | all finish at 16384 |

  - All 27 cases end in `stop` on every model. No test needs the third rung.
  - gemma4:26b returns v0.40.21's 28 responses byte for byte, thinking included.
  - gemma4:31b changes 9 of 28 responses. At least part of that is the run's state, not the build: `finetext` and its
    repeat, `finetext_probe`, gave two different answers within one run on both builds, and they are the same two
    answers, swapped. Its four quality moves are all in `bbox_contract_adv_real` (IoU 0.033 → 0.122), which it fails on
    both.
  - nemotron3's 40 : 34 lies inside its fold-to-fold spread (18 : 56 to 46 : 21 at v0.40.5 to v0.40.21).
  - **qwen3.8 missed one case.** `bbox_contract_positional_1img` went from 6 of 6 hits to 0 of 6. The answer names all
    six objects in the right layout, but scales every box by about 0.43 in x and 0.74 in y: a slip in the coordinate
    arithmetic, not in what it saw. The 15 earlier think-on runs on this host all scored 6 of 6. Over its other 19 box
    tests the mean declared IoU is 0.964; over all 20 it was 0.951 to 0.964 in those runs.
    Twenty more draws of that case on the fold image, with the gate's settings, all scored 6 of 6 (declared IoU 0.90
    to 0.98, mean 0.96). So it is a rare slip of a sampled model: 1 in 21 here, 0 in 15 before.

**Qwen4 (`qwen4:35b-a3b-q4_K_M`) on the fold image.** MTP drafting is on, there is no `GGML_ASSERT`, and all four
requests end in `stop`. One large scene image:

| request | prompt tokens | generation | result |
|---|---|---|---|
| describe, think off | 2072 | 58.5 tok/s | `stop` |
| describe, think on | 2071 | 61.5 tok/s | `stop` |
| ground 6 labels (JSON schema, norm-1000), think off | 2132 | 55.0 tok/s | 6 of 6, mean IoU 0.985 |
| the same, think on | 2131 | 61.3 tok/s | 6 of 6, mean IoU 0.960 |

## Upstream state of what the fork carries (2026-12-20)

- ollama/ollama#19393, #17857 and #20189 (the scheduler's GPU memory) are still open, so those carries stay.
- ollama/ollama#20213 is still open and still needed: v0.40.25's CUDA Mamba2 scan has the unstable softplus.
- ollama/ollama#20214 conflicts: upstream's #20338 turned TF32 off in the lfm3audio tests. The laya half is still missing.
