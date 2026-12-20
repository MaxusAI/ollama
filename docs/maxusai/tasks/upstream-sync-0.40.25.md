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

## Status (2026-12-20)

| gate | state |
|---|---|
| 1, the merge | **done**: `7462d4d31`. 20 conflicted files, resolved below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` with Go 1.26.12 (86 packages ok). The MLX tests skip there, without libmlx; `mlxtest-0425.sh` runs them on the image's CUDA payload |
| 2, docs and paths | **clean**: `check_source_paths.py --changed-since origin/main` resolves every reference |
| 3, the patch series | **re-cut and compiling**: all eight patches apply in order to a fresh b13494 (`22089e2be`) with plain `git apply` (below). The patched `libmtmd` and the compat sources compile. **903's compile gate passes** on sm_75 and sm_120a, its mutation firing in all four CUDA tables (`tasks/mmq-compile-0425.sh`). The guard-page gate has not run yet; its drivers are in (`tasks/mmq-0425-gate.sh`) |
| 4, image | **built** 2026-12-20 18:56 in 3 h 27 min: `maxusai/ollama:sync-0.40.25-fold` from `e7ba32554`, stamp `0.40.21-dynres-10-ge7ba325`, llama-server `22089e2be`, libmlx `0.32.5-108-g30cf178`. Served code has not changed since |
| MLX tests | **the twelve tests the fold ported pass** (scale test, vision goldens and e2e among them, none skipped), on the image's payload on sm_120a. The first chain had stopped here without running a test: `golang:1.26` is go 1.26.11, `go.mod` asks for 1.26.12, and the driver did not let Go fetch it (fixed in `84a8f09ab`). Of 45 failing tests, 5 are v0.40.21's known reds and about 36 are upstream's disk-cache tests refusing a `/tmp` on the root disk (driver fixed in `da95fef35`). **The fork fails no MLX test that upstream's own v0.40.25 tree passes** on the same payload and GPU (below) |
| 903 guard-page gate | **passes** on sm_75 and sm_120a (`tasks/mmq-0425-gate.sh`); the fused kernels are reached on sm_75 |
| 5, canary and preflight | **passes**, 19:56-21:03: all six ladders equal v0.40.21's, apart from qwen35's max now being a flag. Preflight `cuda` PASS=21 SKIP=8 and `mlx-cuda` PASS=11 SKIP=18, every check with the status it had in v0.40.21's canary; the qwen2.5vl poison probe passes; 0 `cudaMemcpy` errors, 0 OOMs. **Profiles committed:** `cuda-0-40-25` / `mlx-cuda-0-40-25` and `[poison.cuda-0-40-25]`; `test_verdicts.py` passes 304 tests, and a wrong pin, a missing poison entry, a pattern that also claims the interim stamp and a `["min"]` qwen35 row each fail it |
| 6, campaigns | **CUDA: done** (`tasks/gate6-0425.sh`, 21:03-01:01, rc=0). gemma4 31b and e4b answer byte for byte as production does. **gemma4 26b-a4b does not, and its loop gate fails by one test, 3 against 2: a decision for the maintainer** (below) |
| Metal | **early check passes** at `d7a7b5148`: the three scale tests pass, and the three qwen4_exp failures were a test fixture in upstream's form, fixed in `76c863d81` (191 pass). `TestKernelAtomicZeroedOutputs` crashes Apple's Metal compiler on macOS 26.7.3; the test is upstream's and no served kernel uses float atomics on device memory. Gates to come |
| gfx1151 | **early check passes** at `23af6863f`: 903 under hipcc (all ten tables), token ladders, memory and speed; one behaviour change, qwen3-vl's image cap (below), is an open decision. Gate 6 running |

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
| qwen3-vl (`qwen3vl`, `qwen3vlmoe`) | the file's `vision.longest_edge`; 16384 when the key is missing | 2116 | 4096, with the 1024 floor. **Halves a 4K image: an open decision, below** |
| qwen4 | 4096 | 2116 | 4096 |
| muse-glimmer (GGUF) | 4096 | 1024 | 4096 |
| nemotron-3.5 super and bolt | 3328, from their metadata | 2116 | 256 to 3328, as nemotron3 |
| glmocr (not served here) | 4096 | 2116 | 4096 |

- No served Qwen GGUF declares a maximum of its own (read from production's `/api/show`), so the flag overrides nothing
  for them. qwen3-vl is the exception: our compat handler copies `vision.longest_edge` into the projector's maximum, and
  uses 16777216 pixels when the key is missing.
- **Open decision: qwen3-vl's cap.** The gfx1151 host measured a 3840×2160 image on qwen3-vl:30b at 8160 tokens on
  production and 4080 on the fold. Upstream Ollama v0.40.25 passes only the floor, so it serves 2116. Production on the
  CUDA host has not loaded qwen3-vl since 2026-12-17, and its store holds only the 2b and 4b thinking models. The
  proposal on the PR:
  - if a reading test on 4K pages shows the higher cap reads better, and its load memory fits, pass the file's own
    ceiling for those two architectures, and make `ImageTokensForSize` and `MaxImageTokens` use the same value;
  - if not, keep 4096.
  - Either way, `visionServerArgs`' comment ("served at up to 4096") is wrong for them and gets corrected.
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
- **The cause is not found.** The image's `llama-server-cuda_v13` stage was rebuilt with the image's builder, arguments
  and cache, once as is and once per probe, each probe a temporary compat patch that was never committed. Then one
  think-off 26b-a4b cell per library, mounted over the fold image's, as in gate 6 (`preflight-runs/attr-0425-files`):

  | run | the fold's 28 response files | production's |
  |---|---|---|
  | control: the stage rebuilt as is (same hash as the image's library) | 28 identical | 7 |
  | 622b72154 reverted (MoE MMQ tiles widened on Blackwell) | 28 | 7 |
  | 4e3b93a46's three result-row bounds restored (the fix of a store past the expert rows in one-token mat-vec) | 28 | 7 |
  | 8142a9c76 reverted (gate and up weight reads split in small-k mat-vec) | 28 | 7 |
  | both images with `GGML_CUDA_DISABLE_FUSION=1`: fold against production | 5 | |

  - The control shows the cell is deterministic across loads, so a byte comparison can attribute.
  - 622b72154 was my first suspect, from reading the diff. It only applies when an expert sees 2 to 16 tokens, which
    neither greedy decode (1) nor a 2048-token prefill reaches.
  - Turning fusion off moves both images' answers (4 of 28 files unchanged on each) and leaves them different from each
    other, so the change is not confined to fused kernels.
  - Finding the commit takes a bisect of b12973..b13494 (about 520 commits, 9 steps of a rebuild and one cell each).
- One greedy path per cell: the build's behaviour, not a rate.

All 412 files of the run are in `preflight-runs/gate6-0425-files`.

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
  claims with the old pins. The canary measures against a run-local copy (`tasks/exp-0425.py`) until `cuda-0-40-25`
  exists.
- **Metal:** `go test ./mlxrunner/model/qwen4_exp/ ./mlxrunner/model/qwen3_5/`, for the expert kernels. Upstream's
  `randomExpertBank` drew global scales in upstream's ×2688 form, so every expert output came out 2688 times too large
  and three tests failed on cancellation; it now draws in the stored form (`76c863d81`).
- **gfx1151:** 903 under hipcc, where the guard must name all ten tables.

## Upstream state of what the fork carries (2026-12-20)

- ollama/ollama#19393, #17857 and #20189 (the scheduler's GPU memory) are still open, so those carries stay.
- ollama/ollama#20213 is still open and still needed: v0.40.25's CUDA Mamba2 scan has the unstable softplus.
- ollama/ollama#20214 conflicts: upstream's #20338 turned TF32 off in the lfm3audio tests. The laya half is still missing.
