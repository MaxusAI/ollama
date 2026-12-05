# TASK: fold upstream v0.40.21

Upstream [v0.40.21](https://github.com/ollama/ollama/releases/tag/v0.40.21) (2026-12-04) folds onto `main` at
`4a2d166cc`: the v0.40.19-dynres tag (`c59b25413`), the deploy docs for gfx1151 (#521) and the CUDA host (#522).
- **Size:** v0.40.19..v0.40.21 is 43 commits, 150 files, +13,607/−1,452. It takes v0.40.20 (39 commits) on the way.
- **Where:** branch `task/upstream-sync-0.40.21`, on the CUDA host (`ai-server/mlx-cuda`).
- **Why now:** v0.40.21 is upstream's latest final release and serves Qwen4-35B-A3B (`qwen4`). On the GGUF path
  that model needs b12973: llama.cpp's 74e7f4465 changes the `qwen4exp` graph, vocabulary and chat parsing for it.
  The fork's v0.40.19 payload (b12734) predates that commit.
- **What upstream brings:**
  - models: Qwen4-35B-A3B (5b221ce2b on MLX, b12973 on llama.cpp); Molmo 3 on MLX, which the release notes say is
    Apple silicon only for now (b5f0eb268); Medgemma 2;
  - gemma4 on MLX honours larger declared image budgets (11149476d, #20054): **this meets the fork's image budget
    work** (below);
  - MLX keeps a chat's restore points unless memory is short (d0e848237), and batches Inkling speculative
    verification on Metal (97e8bebfd);
  - Gemma 4 tool-call parsing repairs (#20046, #20049), OpenAI-compatible completion changes, `ollama show`
    licenses, sm120 in the Windows-on-Arm CUDA preset;
  - `ollama launch` and app work, which the server does not use.

## Status (2026-12-05)

| gate | state |
|---|---|
| 1, the merge | **done**: `163369cb0`. 10 conflicted files, resolved below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` (81 packages ok). The MLX tests skip without libmlx; `mlxtest-0421.sh` runs them on the image's CUDA payload |
| 2, docs and paths | **clean**: `check_source_paths.py --changed-since origin/main` resolves every reference |
| 3, the patch series | **passes, no re-cut**: all eight patches (001, 002, 004, 005, 801, 802, 805, 903) apply in order to a fresh b12973 (`59b716523`) with plain `git apply`. **903 compile gate passes** on sm_75 and sm_120a, its mutation firing in all 10 config tables, as at b12734 (`tasks/mmq-compile-0421.sh`). **903's guard-page gate passes on sm_75 and sm_120a** (`tasks/mmq-0421-gate.sh`, 11:54-13:05): the branch passes every case in every mode (stock, exact-size memcheck, guard on src1, guard on ids_dst) with no illegal access, and each pass is backed by a faulting control, as below |
| 4, image | **building** (`tasks/build-0421.sh`, from 2026-12-05 11:49 at `163369cb0`, stamp `0.40.19-dynres-5-g163369c`). The builder's cache evicted the 7.65 GB ROCm base layer again after the v0.40.19 swap, so the build starts with that download |
| 5, preflight | armed: `tasks/canary-0421.sh` runs after the MLX tests, against a run-local `cuda-0-40-21` / `mlx-cuda-0-40-21` pair with its own `[poison.cuda-0-40-21]` (`tasks/exp-0421.py`) |
| 6, campaigns | armed: `tasks/gate6-0421.sh` after the canary, fold against production (v0.40.19-dynres), think-off then the full think-on ladder |
| deploy | not started |

## Native inputs

| input | v0.40.19 fold | v0.40.21 |
|---|---|---|
| `LLAMA_CPP_VERSION` | b12734 | **b12973** (`59b716523`; b12910 at v0.40.20) |
| `MLX_VERSION` | `fc344c98` | **`6a4891e5`** (v0.40.20) |
| `MLX_C_VERSION` | `a26f2d58` | `a26f2d58` (unchanged) |

- **llama.cpp b12734..b12973** is 239 commits: 4 in `tools/mtmd`, 37 in `ggml-cuda` (11 flash-attention, 5 MMQ).
  Those that touch what the fork serves:
  - 74e7f4465, `qwen4exp` for Qwen4-35B-A3B. Its vision tower converts as "an unmodified Qwen3-VL ViT"
    (`conversion/qwen4exp.py`), so it runs on mtmd's existing Qwen3-VL projector; no `tools/mtmd` change.
  - 11 flash-attention commits, among them 5b1ba66b5 and 386e41466 (K/V read through `kv_rows`), 786da8594 (`ncols2`
    selection for MMA FA) and aa631e031 (FA bias API, also in `tools/mtmd`): gemma4's loop gate runs again.
  - 5 MMQ commits, among them 2a8bf0f59 (NVFP4 MMQ y-scale over-read in the stream-k fixup) and 94f17f659 (few-row
    MMQ for NVFP4): the code 903 guards.
  - 09c141064 and 3fcb10c06, BF16 `src1` in `MUL_MAT` / `MUL_MAT_ID` and the matching `supports_op` checks.
- **MLX fc344c98..6a4891e5** is 114 commits over 226 files, 45 of them CUDA. Among them: bd2d1fb4 (looped row
  reductions across blocks), 52e02c58 (merged-axes overflow in reduce), 8e98fb8a (fused SDPA for causal head_dim 256
  at 512 to 1023 query rows), 07fff01c (CPU accumulation precision in fp quantized matmul) and 96ee1b3f (a CUDA graph
  hang with older drivers). Check each kernel fix against the served models' dimensions before attributing a moved
  cell to it.

## The merge

`git merge v0.40.21` onto `4a2d166cc` (`163369cb0`): 9 content conflicts and 1 modify/delete, in two areas.

| file | hunks | area |
|---|---|---|
| `mlxrunner/client.go` | 2 | the fork's MLX runner on upstream's batch scheduler (ported in the v0.40.19 fold) |
| `mlxrunner/pipeline.go` | 3 | same |
| `mlxrunner/scheduler.go` | 2 | same |
| `mlxrunner/speculate.go` | 1 | same |
| `server/routes.go` | 2 | same, plus upstream's server changes |
| `mlxrunner/model/gemma4/media.go` | 1 | gemma4 MLX vision: upstream's #20054 against the fork's budget work |
| `mlxrunner/model/gemma4/media_test.go` | 2 | same |
| `mlxrunner/model/gemma4/vision.go` | 2 | same |
| `mlxrunner/model/gemma4/vision_test.go` | 2 | same |
| `mlxrunner/model/gemma4/process_image.go` | modify/delete | the fork deleted it; #20054 adds 3 lines to it |

- **#20054 cannot be taken as text.** It reads `vision_soft_tokens_per_image` from a checkpoint's config and, when
  it exceeds the default 280, skips smaller budgets in `dynamicVisionTargetSize`. The fork has no such function: the
  v0.40.19 merge (`76fbac998`) dropped `process_image.go`, and gemma4 on MLX sizes images per request through
  `PrepareMediaWithBudget` and `llm.BudgetFillSize` (ADR 0008). The resolution decides whether a declared
  checkpoint budget becomes a floor under the request's budget, and the gemma4 MLX goldens and ladders decide
  whether anything moved.
- **The runner conflicts** come mostly from 641fe1b18 (Molmo 3 grounding, #20131), which touches all five files.
  b5f0eb268 (Molmo 3 on MLX) adds to `pipeline.go`, 07798c63e (a test fake) to `scheduler.go`, and `routes.go`
  also takes ce94980ea, 83931ae4e and 0af46ed42 (completion chunks after a parser error).

**Resolutions:**
- `mlxrunner/client.go`: the fork's `CompletionRequest` (draft limit, truncate and shift, intermediate metrics) with
  upstream's `JSONDocument`, carried in `Completion`.
- `mlxrunner/speculate.go`: `draftingEnabled` keeps the fork's reasons not to draft (logprobs, `draft_num_predict`
  0, a grammar under `OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0`) and adds upstream's: a JSON document request.
- `mlxrunner/pipeline.go`: `growOpeningChunk` (ADR 0014) before upstream's grounding capture; `generationOutput`
  keeps the stopper and intermediate metrics and gains upstream's document flag, under which `consume` streams
  nothing.
- `mlxrunner/scheduler.go`: upstream's `memoryObserver` with the fork's idle `memory peak/held` log. The fork's held
  stop prefix is flushed in upstream's non-grounding branch of `finish`, before the final response.
- `server/routes.go`: the fork's two-pass loops, with upstream's guard against chunks that arrive after a parser
  error (0af46ed42) in both handlers, and `JSONDocument` only on a constrained pass, so a deferred first pass
  still streams its thinking.
- `mlxrunner/model/gemma4` (`media.go`, `vision.go`, their tests, `process_image.go`): the fork's, and
  `process_image.go` stays deleted. #20054's floor only matters below 1120 soft tokens, the fork's default (ADR
  0008); in the fork it would override a request that asks for fewer.
- `mlxrunner/client_grounding_test.go` (upstream's new test): its expected grammar carries the fork's whitespace
  bound (`max_whitespace_cnt`, `maxWhitespaceRun`).

**Projector cases.** `tools/mtmd` b12734..b12973 changes no projector of a served model (gemma4v, qwen25vl,
qwen3vl, the nemotron projectors): the four commits add the `hy_v4_flash` projector, pad audio rows for deepstack
vision models, and rename the flash-attention sinks call in `build_attn` (`add_sinks` to `set_sinks`, aa631e031).

## Gate 3: 903 at b12973

The guard-page gate ran the six variants of the v0.40.19 fold on b12973 + 805 + 903 (every anchor of
`mmq-variant-0421.py` holds there). Two findings:

- **The gate's own pass rule broke at b12973.** It counted a case as passed only on `1/1 tests passed`. b12973's
  09c141064 (a BF16 `src1` in `MUL_MAT_ID`) adds a second test to the fused `fu_id17b` case, which then printed
  `2/2 tests passed` and scored 0 in every mode, on both GPUs, controls included. `mmq-rules-gpu-0421.sh` now
  takes N/N for any N > 0. The run's rows were re-scored from their logs with that rule (19 rows on each GPU, all
  `fu_id17b`; the old scoring is kept beside them), and the tables were regenerated with `mmq-rules-table.py`.
- **With the rule fixed:** the branch (`pr462`) passes all 5 cases on sm_75 and all 10 on sm_120a in every mode,
  with no illegal access and 0 memcheck errors. The src1 control faults on the dense and plain id cases, as before.
  The ids_dst control faults on every id case on both GPUs, including all four fused NVFP4 cases on sm_120a. One of
  them, `fu_nvfp4_w4a8_id150`, faulted in 2 of 3 runs (3 of 3 at b12734). The fused kernel is reached as at
  b12734, `fu_id17b` now in both of its tests.

## MLX tests: the six reds shared with v0.40.19

`tasks/mlxtest-0421.sh` (GPU0, 2026-12-06 01:05-01:21) loaded MLX and failed 7 top-level tests in 6 packages, 22 FAIL
lines counting subtests. Its summary printed "FAIL 13" packages because `^FAIL` also matched the bare `FAIL` lines;
the count is fixed. `TestMolmoGroundedChunkedPrefill` is the fold's, fixed in `1b2504d8d`. The other six are the ones
the v0.40.19 record proved upstream's on upstream's own tree; that fold's two flaky tests (`TestDecodeBlockDraft`,
`TestOrderedWindowAppendsInPlace`) passed here. That record filed the six as "upstream's tests meeting CUDA's
numerics". They have three causes, and one of them is a kernel bug.

**Method.** A host-only probe (2026-12-06 08:55-09:31) ran the six twice each (`-count=2`):
- trees: the fold (`1b2504d8d`) and stock v0.40.21 (`e0e730131`);
- payload: the fold's. Its MLX is `6a4891e5`, and its MLX-C carries upstream's two patches; the fork adds no MLX or
  MLX-C patch of its own;
- GPUs: an RTX 2080 Ti (sm_75, which has no TF32 and no native bf16 arithmetic) and the RTX PRO 6000 (sm_120);
- a third arm on sm_120 with `MLX_ENABLE_TF32=0`.

The predictions were written into the probe before it ran. One was wrong (below).

| test | sm_75 | sm_120 | sm_120, TF32 off | cause |
|---|---|---|---|---|
| `TestMamba2ScanSoftplusExtremes` | FAIL 2 | FAIL 2 | FAIL 2 | kernel bug |
| `TestConvolutionOracle` (dflash) | PASS 2 | FAIL 2 | FAIL 2 | bf16 contraction |
| `TestConvolutionCompiledMatchesEager` (dflash) | PASS 2 | FAIL 2 | FAIL 2 | bf16 contraction |
| `TestDraftCompiledStepsMatchEager` (inkling2) | PASS 2 | FAIL 2 | FAIL 2 | bf16 contraction |
| `TestBatchMatchesIndividualDecisions` (laya) | PASS 2 | FAIL 2 | PASS 2 | TF32 |
| `TestEncoderBlocksMatchWhole` (lfm3audio) | PASS 2 | FAIL 2 | PASS 2 | TF32 |

Every cell holds for both trees: on each GPU the fold and stock print the same assertion lines (sorted and
deduplicated, the sets hash the same). The sm_120 set is the overnight full run's. Turning TF32 off removes exactly
the laya and lfm3audio lines and changes no other line.

- **Mamba2: the CUDA scan has an unstable softplus. This is a bug, and it is upstream's.**
  - The CUDA translation in `mlx/mamba2_scan.go` (#18657, 2026-10-13) computes `logf(1.0f + expf(dt_raw))`.
  - The Metal source got `max(dt_raw, 0) + log1p(exp(-abs(dt_raw)))` two days later in #19030, together with this
    test. The CUDA string was not updated, and upstream `main` (`5823000cf`, 2026-12-04) still has it.
  - Above about 88.7, `expf` overflows: dt becomes inf, and the decay `exp(inf * 0)` becomes NaN. The NaN then stays
    in that head's state for the rest of the sequence. Below about -17, `1 + exp` rounds to 1 and dt to 0.
  - Only state 32 fails, because the graph fallback (state 31) uses MLX's `Softplus`.
  - The stable form in the CUDA string (two lines) passes all seven Mamba2 tests, twice, on both GPUs. The fix legs
    used a fresh kernel cache, so the old kernel could not be served.
  - Reach: `nn.Mamba2Scan`, which only `nemotron_h` calls on the MLX engine. The served nemotron models are GGUF, so
    nothing served runs this kernel today.
- **TF32: the two tests lack the opt-out that upstream's other packages carry.**
  - MLX's CUDA backend defaults `MLX_ENABLE_TF32` to 1. Float32 matmuls then run as `CUBLAS_COMPUTE_32F_FAST_TF32`,
    and float32 convolutions run on tensor cores.
  - Upstream's other path-equality tests set it to 0 before MLX caches the mode: in `TestMain` in lfm3speech, molmo3
    and ripple, and per test in phonon. laya's `newModel` sets it at load ("Laya needs extra precision").
  - The laya test builds `Model{}` directly, and the lfm3audio package has no `TestMain`. Both therefore compare two
    float32 paths under TF32, against 1e-5.
  - For laya this affects the test only. The lfm3audio encoder runs under TF32 in any process where nothing turned
    it off. Neither model is served here.
- **bf16 contraction: compiled kernels round a multiply-add once.**
  - MLX compiles fused kernels with NVRTC and no `--fmad=false` (unchanged on MLX `main`). So a bf16 multiply and
    the add after it can become one `fma.rn.bf16`, while the eager ops round the product to bf16 first.
  - In the cached sm_120 SASS, all 682 `HFMA2.BF16_V2` in the dflash convolution kernel are `a*b + c` on registers,
    and no separate bf16 multiply or add is left. The inkling2 gated-state kernel has 196 such FMAs beside its plain
    `HMUL2.BF16` and `HADD2.BF16`.
  - An emulation that rounds each multiply-add once reproduces the oracle's first mismatch exactly at all eight
    lengths: index 4, -0.1494140625 against -0.1484375.
  - sm_75 has no bf16 arithmetic: it computes in float32 and converts back, so it passes.
  - The tests' premise, that compiled steps "keep the rounding of the separate ops they replace", holds on Metal and
    on sm_75, not on sm_80 and later.
  - Effect: one bf16 ulp in two draft heads (DFlash2 and Inkling 2's draft). The target model verifies their
    proposals, so output does not change.
- **The wrong prediction.** The probe predicted that inkling2 would fail on both GPUs through float32 contraction. Its test inputs
  are bf16 (`draftTestValues` ends in `AsType(DTypeBFloat16)`), so it is the bf16 case, and the sm_75 pass fits that.

None of the six blocks the fold: they fail the same way on stock upstream, and none is on a served path. Upstream
could take three changes; none is filed, and posting needs the maintainer's word:
- the two-line Mamba2 fix, with its own test as the regression test;
- `TestMain` TF32 opt-outs in the laya and lfm3audio test packages;
- for the contraction, either a CUDA tolerance of one bf16 ulp in the three tests, or `--fmad=false` in MLX's
  NVRTC options. The second is an MLX change, and its speed cost needs measuring.

Results, probe scripts, the fix's diff and the SASS: `preflight-runs/mlxreds-0421/` on the CUDA host's mirror (not in
this repo).

## Qwen4 on this fork

- **CUDA serves it through llama.cpp.** The library's `qwen4:35b-a3b-q4_K_M` (also `35b-a3b` and `latest`) ships a
  33.60 GiB model layer and a 0.84 GiB projector layer (public registry manifests, read 2026-12-05). The projector
  is Qwen3-VL's (above).
- **MLX carries no Qwen4 vision in v0.40.21.** `mlxrunner/model/qwen4_exp` registers
  `Qwen4MoeForConditionalGeneration` with no vision module, so on MLX the model is text-only.
- **No image token floor reaches it.** `visionServerArgs` gives the Qwen-VL arches (qwen2vl to qwen35moe) the
  1024-token `--image-min-tokens` floor that mtmd asks for, and gemma4 and nemotron_h_omni a full budget. Qwen4's
  GGUF arch is `qwen4exp` (to confirm on the pulled file), which takes the default branch and gets neither, so its
  Qwen3-VL projector runs at mtmd's own 8 to 4096 tokens unless the projector's metadata sets limits. Upstream's
  v0.40.21 (`qwenVLServerArgs`) leaves it out too. Adding `qwen4exp` to that case is a separate change with its own
  ladder, not part of this fold.
- **Pull it with the stock client.** The fold's interim builds stamp `0.40.19-dynres-N`. If the library requires
  0.40.21 for `qwen4`, an interim build cannot pull it; pull with upstream's own 0.40.21 into the same store.

## What the gates must re-measure

- **The build stamp claims the wrong profile.** After the merge, `scripts/env.sh` stamps the fold's builds
  `0.40.19-dynres-N-g<sha>`, which `cuda-0-40-19`'s version pattern claims, with b12734 and `fc344c98` as its pins.
  The canary measures against a run-local profile copy, as `tasks/exp-0419.py` did, until `cuda-0-40-21` exists.
- **gemma4 MLX vision**, for the #20054 resolution: goldens, ladders and the 004 budget fill on both MLX hosts.
- **gemma4 loops**: the full think-on ladder, for the flash-attention commits.
- **903**: compile, mutation and guard-page gates at b12973, for the MMQ commits.
- **qwen2.5vl**: the poison probe, now a profile entry; `cuda-0-40-21` must carry its own.
- **The MLX runner** on the merged scheduler: the two-pass format cells, the `num_ctx` ladder, and a forced OOM.
- **Projector cases**: diff the mtmd projector code of every served model between b12734 and b12973.

## Open

- gfx1151 and Metal legs run on their own hosts once the CUDA image exists.
- Whether Qwen4 joins the served set, and its preflight rows, is the maintainer's call after the fold.
