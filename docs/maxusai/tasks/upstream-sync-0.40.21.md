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

## Status (2026-12-10)

| gate | state |
|---|---|
| 1, the merge | **done**: `163369cb0`. 10 conflicted files, resolved below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` (81 packages ok). The MLX tests skip without libmlx; `mlxtest-0421.sh` runs them on the image's CUDA payload |
| 2, docs and paths | **clean**: `check_source_paths.py --changed-since origin/main` resolves every reference |
| 3, the patch series | **passes, no re-cut**: all eight patches (001, 002, 004, 005, 801, 802, 805, 903) apply in order to a fresh b12973 (`59b716523`) with plain `git apply`. **903 compile gate passes** on sm_75 and sm_120a, its mutation firing in all 10 config tables, as at b12734 (`tasks/mmq-compile-0421.sh`). **903's guard-page gate passes on sm_75 and sm_120a** (`tasks/mmq-0421-gate.sh`, 11:54-13:05): the branch passes every case in every mode (stock, exact-size memcheck, guard on src1, guard on ids_dst) with no illegal access, and each pass is backed by a faulting control, as below |
| 4, image | **CUDA: built**: `maxusai/ollama:sync-0.40.21-fold` (`94421f7052b0`) at `8649b83ec`, stamp `0.40.19-dynres-8-g8649b83`, done 2026-12-06 01:04. `llama-server` reports `59b716523`; the image's libmlx carries `0.32.5-48-g6a4891e` (MLX `6a4891e5`). Four tries failed in `go mod download`, before anything compiled (2026-12-05 16:14 to 20:04): proxy.golang.org reset the stream while CUDA package downloads filled the link, and the stages warmed for the retries did not stay in the builder's cache. The fifth try built from those stages exported to a local cache, with both `go mod download` steps cached. The build script's libmlx check printed a vacuous warning, because the runtime image has no `strings`; `f58131e1e` reads the version with `grep -a` and stops on an empty or wrong one. The commits after `8649b83ec` change docs, that script and one test (`1b2504d8d`), so the image stands for the branch |
| MLX tests | **7 top-level reds in 6 packages, none the fold's to keep** (`tasks/mlxtest-0421.sh`, 01:05-01:21). The fold's own red, `TestMolmoGroundedChunkedPrefill`, is fixed in `1b2504d8d`. The six shared with v0.40.19 fail the same way on stock v0.40.21 (below); two upstream PRs cover three of them |
| 5, preflight | **CUDA: passes** (`tasks/canary-0421.sh`, 01:21-02:36, after the MLX tests, run-local profiles `cuda-0-40-21` / `mlx-cuda-0-40-21` from `tasks/exp-0421.py`). All six ladders, three on llama.cpp and three on MLX, rc=0. Preflight CUDA PASS=21 SKIP=8 and `mlx-cuda` PASS=11 SKIP=18, both rc=0, as production's own post-deploy run of v0.40.19. The qwen2.5vl poison probe runs from the profile's own entry and passes. 0 `cudaMemcpy` errors, 0 OOMs. **Profiles committed** (2026-12-08): `cuda-0-40-21` / `mlx-cuda-0-40-21` and `[poison.cuda-0-40-21]`, the 0-40-19 rows carried after all six ladders measured equal to them (models, prefixes and, on llama.cpp, pixel budgets too); the 0-40-19 pair stays for the rollback target and keeps the interim stamps. The canary's runs are in `preflight/runs/`, and `test_verdicts.py` passes 291 tests |
| 6, campaigns | **CUDA: done** (`tasks/gate6-0421.sh`, 02:36-06:31, rc=0): the fold answers byte for byte as production does in all 5 cells. `cmp_scored.py` 0 : 0 everywhere; the 26b-a4b loop gate passes, 2 against 2; 31b converged at 16384 in both arms (below) |
| gfx1151 (`amd-server`) | gates 3-6 and think-on pass on `163369cb0`; `rocm7-0-40-21` in #528 (merged 2026-12-08), below |
| Metal | the leg's results and the `mlx-metal-0-40-21` / `metal-0-40-21` profiles in #525 (merged 2026-12-10), [metal-leg-0.40.21.md](metal-leg-0.40.21.md) |
| deploy, CUDA | **done**: production on the CUDA host serves the tag `v0.40.21-dynres` since 2026-12-10 14:44:03 (`0.40.21-dynres-0-g3f465c2`), and its own preflight passes on both platforms (below). llama.cpp #33687 (fused MoE MMQ "invalid argument", also confirmed on a 2080 Ti with CUDA 13.0) does not reproduce on this host's 2080 Ti with the fold, directly or through ollama (below). **Since 2026-12-17 11:21:42 it serves `main` past the tag** (`0.40.21-dynres-7-g4d6951b`: #534 and #536, the scheduler's GPU memory counts), with the same preflight result, check for check (below) |
| deploy, gfx1151 | **done**: production on gfx1151 serves the tag since 2026-12-10 14:28 (`0.40.21-dynres-0-g3f465c2`). `rocm7-0-40-21` passes on the release image and on production, PASS=27 SKIP=5; [the 2026-12-10 decision](../amd-upgrade-gate.md#decision-2026-12-10--v04021-dynres-promoted-the-payload-moves-to-b12973) |
| deploy, Apple Silicon | **done**: production on the Metal host serves the tag since 2026-12-10 17:53 (`0.40.21-dynres-0-g3f465c2`), both halves built at the tag. `mlx-metal-0-40-21` and `metal-0-40-21` pass on the tag's stage and on production, and the deploy smoke passes on both (below) |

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
could take three changes. Two are filed, on the maintainer's word (2026-12-06):
- the two-line Mamba2 fix, with its own test as the regression test:
  [ollama/ollama#20213](https://github.com/ollama/ollama/pull/20213);
- `TestMain` TF32 opt-outs in the laya and lfm3audio test packages:
  [ollama/ollama#20214](https://github.com/ollama/ollama/pull/20214), test files only.

Each was re-run on upstream `main` (`5823000cf`) before it was filed, three times per arm on both GPUs. On sm_120,
`main` failed the target tests in all 3 runs and the change passed in all 3. On sm_75, `main` failed the Mamba2 test and
the change fixed it, as on sm_120; the laya and lfm3audio tests passed there with and without the change.

The third is not filed: for the contraction, either a CUDA tolerance of one bf16 ulp in the three tests, or
`--fmad=false` in MLX's NVRTC options. The second is an MLX change, and its speed cost needs measuring.

Results, probe scripts, the fix's diff and the SASS: `preflight-runs/mlxreds-0421/` on the CUDA host's mirror (not in
this repo). The two upstream PRs' runs: `preflight-runs/mamba2-softplus-pr-20213/` and
`preflight-runs/mlx-tf32-testmain-pr/`.

## Gate 6: gemma4, fold against production (CUDA, 2026-12-06)

`tasks/gate6-0421.sh`, 02:36-06:31, GPU0, suite tree `f58131e1e`. Two arms, each a cold container per model with
production's env, one greedy run per cell:
- `t0421f_` / `l0421f_`: the fold, `0.40.19-dynres-8-g8649b83` (b12973);
- `t0421p_` / `l0421p_`: production's image `v0.40.19-dynres`, `0.40.19-dynres-0-gc59b254` (b12734).

Production is the previous fold, so this one control isolates b12734 → b12973 and the merge.
- **Coverage:** think-off on gemma4 31b, 26b-a4b and e4b; think-on on 26b-a4b and 31b, on the full ladder 16384 → 131072.
- **No cell errored.** Every rung launched llama-server at `-b 2048 -ub 2048`.

- **The two builds answer identically.** The fold wrote 140 response files and 56 thinking files, and each is
  byte-identical to production's twin. Their score files differ only in timings, `server_version` and `tag`.
  `cmp_scored.py` prints 0 : 0 quality moves and 0 label changes in each of the 5 cells (27 tests each).
- **Think-on, 26b-a4b: the loop gate passes, 2 against 2.** Both arms end 2 of 27 tests on `length` at 131072:
  `multi_3img_anchored` and `bbox_contract_reasoning`.
  - Their thinking traces (865,583 and 230,732 characters) are byte-identical to the v0.40.19 fold's (`l0419f_`, b12734).
    That record's loop profile therefore applies unchanged: both are repetition loops.
  - History: b11081 1 vs 6 on sm_120, b11669 1 vs 2, b11963 3 vs 3, b12177 2 vs 3, b12734 2 vs 3, b12973 2 vs 2.
    Production is b12734 now, which loops in the same 2 tests it did as v0.40.19's fold.
- **31b converged at 16384 in both arms.** All 27 tests ended on `stop`.
- One greedy path per cell: the build's behaviour, not a rate.

The script's "1 / 1" NOT CONVERGED line counts ladders, not tests. All 412 files of the run are in
`preflight-runs/gate6-0421-files`.

## Deploy on CUDA (2026-12-10)

On the maintainer's word, `tasks/chain-v0421-deploy.sh` took production from `v0.40.19-dynres` to the tag
`v0.40.21-dynres` (`3f465c263`, #523's merge; tree tested first: `go build`, `go vet` and `go test ./...` pass, 81
packages):
- **Swap** (`tasks/swap-v0421.sh`, done 14:43:46): the tag's Go binary onto `sync-0.40.21-fold`, as
  `maxusai/ollama:v0.40.21-dynres`.
  - Since the image's `8649b83ec` only `docs/` and Go source changed: the fold's one Go test, and #527 from `main`
    (an iGPU's memory pool is classified against host RAM). v0.40.19's swap refused anything outside `docs/`, which
    #527 would have tripped; this one allows Go source, since the binary is rebuilt from the tag.
  - All 5,316 payload files are hash-identical to the gated image, and `llama-server` reports `59b716523`.
- **Container** (`tasks/deploy-v0421.sh`): production was idle, stopped 14:43:52, and the new one answered at 14:44:03,
  11 s later. It sees both GPUs, and its docker settings equal the old one's except for the name and image. The
  v0.40.19 container is kept, stopped, for rollback.
- **Production's own preflight** (`tasks/postdeploy-v0421.sh`, to 15:32): CUDA PASS=21 SKIP=8 and `mlx-cuda` PASS=11
  SKIP=18, both rc=0, as at v0.40.19; the qwen2.5vl poison probe passes. After unload: KV cache f16 in all 9
  allocations, two-pass on, 0 `cudaMemcpy` errors, 0 OOMs, no panic. Runs:
  `preflight/runs/preflight-cuda-0421-prod-g3f465c2.json` and its `mlx-cuda` sibling.

## Deploy on CUDA, main past the tag (2026-12-17)

On the maintainer's word ("merged both, deploy them"), `tasks/chain-main536-deploy.sh` took production from the tag to
`main` at `4d6951b7e`, which adds two scheduler fixes:
- #534 leaves the tensors that stay on the CPU out of a model's predicted GPU memory, and counts each model's buffers.
- #536 carries ollama/ollama#20189: each card's memory is looked up under the name llama-server gives it. Before
  this, a model alone on a card other than the first left that card reading as entirely free.

Both were measured on this host before they merged, on the two PRs. The build is untagged and stamps
`0.40.21-dynres-7-g4d6951b`.
- **Swap** (`tasks/swap-main536.sh`, done 11:19:35): `main`'s Go binary onto `v0.40.21-dynres`, production's image,
  as `maxusai/ollama:main-0.40.21-dynres-7-g4d6951b`.
  - Since the tag only `docs/`, `README.md` and `llm/llama_server.go` with its test changed. That Go is identical to
    the head #536 was measured at (`88a2e8ab0`).
  - All 5,316 payload files are hash-identical to the tag's image, and `llama-server` reports `59b716523`.
- **First attempt, rolled back** (11:19:40 to 11:20:02, 22 s without production). The new container answered, but the
  settings check failed: docker listed `OLLAMA_MLX_DRAFT_UNDER_GRAMMAR` after the container's two other added
  variables, where the command gave it first.
  - Docker does not keep that order. That morning, 2 of the 13 containers created with these `-e` arguments
    reordered them, on either image.
  - The order means nothing while each name is set once. So `tasks/deploy-main536.sh` now sorts the added variables
    and asserts that every name is unique.
  - `tasks/chain-main536-resume.sh` re-ran the deploy and the preflight without rebuilding.
- **Container** (second attempt): production was idle, stopped 11:21:30, and the new one answered at 11:21:42, 12 s
  later. It sees both GPUs, and its docker settings equal the old one's except for the name and image. The tag's
  container is kept, stopped, for rollback.
- **Production's own preflight** (`tasks/postdeploy-main536.sh`, 11:21 to 12:06): CUDA PASS=21 SKIP=8 and `mlx-cuda`
  PASS=11 SKIP=18, both rc=0.
  - On each platform, every one of the 29 checks has the status it had at the tag.
  - The qwen2.5vl poison probe passes.
  - After unload: KV cache f16 in all 9 allocations, two-pass on, 0 `cudaMemcpy` errors, 0 OOMs, no panic.
  - Runs: `preflight/runs/preflight-cuda-0421-prod-g4d6951b.json` and its `mlx-cuda` sibling.

## Deploy on Apple Silicon (2026-12-10)

On the maintainer's word, the Metal host took `:11435` from `v0.40.16-dynres` to the tag `v0.40.21-dynres`
(`3f465c263`). The fold's head had passed the Metal leg's gates first ([metal-leg-0.40.21.md](metal-leg-0.40.21.md)).
The driver scripts stay in the host's campaign directory, as for v0.40.16.
- **Build and stage** (`tag-0421.sh`, done 14:44): both halves built at the tag in a detached worktree with
  `CLEAN_DEPS=1` (MLX `6a4891e5`, MLX-C `a26f2d58`, llama.cpp b12973), assembled into a self-contained stage. On
  `:11437`, against an APFS clone of production's store, in the plist's environment and under production's idle gate:
  preflight `mlx-metal-0-40-21` PASS=26 SKIP=20 and `metal-0-40-21` PASS=10 SKIP=22, and the deploy smoke 4/4
  (two-pass drafting in pass one on MLX, two-pass and an image on a converted GGUF, System One's 400). Runs:
  `preflight/runs/preflight-{mlx-metal,metal}-0421-release-g3f465c2.json` and the host profile.
- **Swap** (17:53): production was idle, with nothing loaded and no request since 2026-11-15. `launchctl bootout`,
  then the binary and the payload (`rsync -a --delete`), each compared equal to the stage, then `launchctl bootstrap`
  with the plist unchanged. The running process carries `OLLAMA_FORMAT_TWO_PASS=1`, `OLLAMA_KV_CACHE_TYPE=f16` and
  `OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0`. The outgoing binary and payload are archived and compared equal to what
  production ran; the rollback is both together ([BINARIES.md](../vision-suite/BINARIES.md)).
- **Production's own checks** (17:54-18:05, not under the idle gate: these are production's own loads): preflight
  `mlx-metal-0-40-21` PASS=26 SKIP=20 and `metal-0-40-21` PASS=10 SKIP=22, as on the stage, and the deploy smoke 4/4.
  Runs: `preflight/runs/preflight-{mlx-metal,metal}-0421-prod-g3f465c2.json`. The smoke's image on
  `gemma4:31b-it-q4_K_M` decoded as 551 tokens on production and 260 on the stage. That is the scheduler's automatic
  batch, not the build: the request sends no `num_ctx`, so it is served at 262144, and the batch steps down to what
  free memory allows at load (`-b/-ub` 1024 on production, 512 on the stage). llama.cpp then caps a non-causal image
  at `n_ubatch` (`cap image_max_tokens (original=1120) to 512`), so neither reached the 1120 ceiling (ADR 0036).
- **What changes on this host**: the plist sets no `OLLAMA_NUM_PARALLEL`, so the MLX runner picks its own slots from
  the request's context (the Metal leg's gate 7, which recommends leaving it unset). MLX's saved chat history is no
  longer capped at 8 GiB per runner; on macOS it is kept until free memory reaches the host's target
  (`mlxrunner/retention.go`).

## llama.cpp #33687 on the 2080 Ti (CUDA, 2026-12-08)

llama.cpp #33687 reports fused MoE MMQ aborting with "invalid argument" (`mmq.cu:344`) on the first request.
- **Where it was seen:** on sm_86 and sm_89 with CUDA 13.1. A confirmation saw it on an RTX 2080 Ti (sm_75) with
  CUDA 13.0, which is this host's GPU1 and the image's toolkit.
- **Why it applies to the fold:** two of the suspected commits are in b12973 and not in b12734: #32610 (few-row NVFP4
  MMQ) and #33600 (internal ops). The failing b12974 differs from b12973 only outside `ggml-cuda`.
- **Why it matters here:** production sees both GPUs, so a model that spills onto GPU1 takes this path.

A host-only probe ran `qwen3.6:35b-a3b-q4_K_M` (22.8 GB, the issue's model family) on GPU1 alone. It compared the fold
image with production's, 3 requests per arm:

| arm | fold (b12973) | production (b12734) |
|---|---|---|
| llama-server with the issue's flags (`-ngl 99 -fa on -c 4096 -np 1 -ncmoe 30`), 47-token prompt | 3 of 3 healthy | 3 of 3 healthy |
| through ollama, with its own MoE offload (27 layers' experts on the CPU, 13 on the GPU) | 3 of 3 healthy | 3 of 3 healthy |

- **The kernels ran on the GPU.** In the direct arms all 42 layers were on the GPU, with 6,231 MiB of model buffers.
  The ollama arms held 7,514 MiB. So the expert matmuls of the layers whose experts stayed on the GPU ran there.
  - The first direct run logged too little to show where the layers went, and was re-run verbose. A bare
    `llama-server` in the image finds no device until `GGML_BACKEND_PATH` names `libggml-cuda.so`, as ollama sets
    it.
- **The abort does not reproduce here.** No build here aborts, so there is no positive control. This says the fold
  is healthy on this host, not that the bug is absent.
- **Why, most likely: the image cannot mix CUDA runtimes.**
  - On 2026-12-08 two later commenters traced the same error to a mixed install. `libggml-cuda` was built with CUDA 13
    but loaded the system's `libcudart.so.12` / `libcublas.so.12`, and reinstalling CUDA 13 fixed it. The original
    reporter has not confirmed that this was their cause.
  - In both images (fold and production), `cuda_v13/libggml-cuda.so` resolves `libcudart.so.13` and
    `libcublas.so.13` from its own directory, by `ldd` in the image, with or without `LD_LIBRARY_PATH`.
  - The image's `cuda_v12` variant carries its own 12.8 runtime, and ollama loads the `cuda_v13` one on this host.
  - The driver (580.126.18 here, 595.99.02 in both reports) was this record's first guess. The runtime mismatch
    explains the error better.
- **GPU0 (sm_120) is the case the issue reports as working.**

Logs and the probe script: `preflight-runs/moe-33687-0421/` on the CUDA host's mirror (not in this repo).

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

## gfx1151 (`amd-server`, 2026-12-05)

**The setup.**
- Image: `maxusai-ollama:0.40.19-dynres-5-g163369c-rocm7-gfx1151`, built with `Dockerfile.rocm` on
  `rocm/dev-ubuntu-24.04:7.2.4-complete` at `163369cb0`. The later commits, up to `8649b83ec`, are docs and gate
  drivers.
- llama-server: commit `59b716523` (b12973).
- A payload-only arm: `main` (`4a2d166cc`) with `LLAMA_CPP_VERSION` b12973 and nothing else, as
  `0.40.19-dynres-4-g4642485`. It is a local commit, not pushed. Its native libraries are byte-identical to the fold
  image's, so gate 6 separates the Go merge from the payload.
- The canary ran in production's environment: f16 KV, flash attention on, two-pass, and two slots
  (`OLLAMA_NUM_PARALLEL=2`). It served a hard-linked clone of production's store.
- gfx1151 serves GGUF through llama-server, so the MLX tests do not run here.

**The results.**
- **Gate 3, 903 under hipcc at b12973.**
  - With all eight patches applied, `mmq.cu` compiles with no errors.
  - The padding mutation fails on the guard's `static_assert` in all ten tables, `rdna3_5` among them, with no
    syntax errors. So `8d19519d4`'s few-row WMMA path is covered.
  - Restored, it compiles.
- **Gate 4.** 16 of the 51 native libraries differ from the v0.40.19 fold image's. 801's marker is in `libmtmd`.
- **Gate 5, `rocm7-0-40-21`.**
  - All 24 ladder values and the three prefixes are byte-identical to `rocm7-0-40-19`'s.
  - Preflight `--quality` passes with PASS=27 SKIP=5 (`runs/preflight-rocm7-0421-canary-g163369c.json`). Every
    check's summary equals v0.40.19's, except the version, pin and image lines and `think_format`'s token counts.
  - 801 works when its variable is set and is inert when it is unset. Unset, it logs nothing over the preflight
    run. With `OLLAMA_CLIP_NODE_STATS=inp_pos`, it meters that node on one nemotron3 image.
- **`think_format` thinks longer, and the payload does it.** The probe samples at temperature 0, so these are
  behaviour moves, not draws. All three still end in valid JSON, inside `num_predict` 4000.

| arch | v0.40.19 (`0.40.16-dynres-7-gf63bedd`) | fold | payload-only |
|---|---|---|---|
| `nemotron_h_omni` | 1052 | 2021 | 2021 |
| `gemma4` | 130 | 180 | 180 |
| `qwen35` | 279 | 280 | 280 |

  The payload-only image gives the fold's counts exactly, and a second run of the fold image repeats them. So the
  move comes from b12973, not from the `routes.go` changes (`0af46ed42`, `JSONDocument`).
- **Gate 6, think-off on four models.** The protocol is v0.40.19's: a cold server per cell and one greedy run per
  cell. `r0421a_` is the fold image, `r0421c_` the payload-only image, and `r0419a_` v0.40.19's recorded cells.

| model | the Go merge alone (`r0421c_` → `r0421a_`) | the whole fold, against v0.40.19 (`r0419a_` → `r0421a_`): fold : v0.40.19 : neutral |
|---|---|---|
| nemotron3 | 0 of 1011 cells differ | 59 of 1012; 11 : 22 : 2 |
| gemma4:26b-a4b | 0 of 1007 | 44 of 1007; 2 : 4 : 1 |
| gemma4:31b | 0 of 1013 | 38 of 1013; 0 : 6 : 2 |
| qwen3.8 | 0 of 1004 | 53 of 1004; 3 : 6 : 5 |

- **The Go merge moves no think-off cell here.** Every score is byte-identical between the two images.
- **Every model finishes all 27 cases** with `stop` and valid JSON.
- **The moves lean toward v0.40.19 this time.** At v0.40.19 they leaned the fold's way (24 : 20, 2 : 2, 4 : 0,
  6 : 4). Most of the weight is in four cells. In three of them, v0.40.19 is the only payload since v0.40.5 that got
  the cell right, and b12973 returns it to its earlier value. The fourth has flipped at every payload:

| cell (IoU declared) | v0.40.5 | v0.40.13 | v0.40.16 | v0.40.19 | fold |
|---|---|---|---|---|---|
| nemotron3 `bbox_contract_real_1img` | 0.165 | 0.164 | 0.168 | 0.872 | 0.17 |
| nemotron3 `bbox_contract_reasoning` | 0.19 | 0.22 | 0.22 | 0.829 | 0.191 |
| gemma4:26b `bboxm_free_noanc_pos` | 0.043 | 0.043 | 0.043 | 0.68 | 0.043 |
| gemma4:31b `bbox_contract_pinned` | 0.044 | 0.849 | 0.044 | 0.847 | 0.044 |

  - The gemma4 cells are y-first answers (`norm1000/yxyx`).
  - The nemotron3 cells still declare `real` validly, and all 6 boxes land as `norm1000/xyxy` (6 best-fit hits). So
    the boxes are right in a frame other than the one declared.
  - These are single greedy paths, so read them as a build's behaviour, not as a rate.
- **Two moves are new against every earlier fold:**
  - nemotron3 `scene_single_anchored`: mean IoU 0.81 → 0.54. It was 0.79–0.81 from v0.40.5 to v0.40.19.
  - gemma4:31b `bbox_contract`: declared IoU 0.96 → 0.85. It was 0.96 from v0.40.5 to v0.40.19.
- **The rest are IoU ticks of ±0.01–0.04 in both directions.**
- **Think-on.** The fold's cells (`r0421on_`) are compared with v0.40.19's (`r0419on_`). Both arms use the #477
  protocol: a ladder from 8192 to 65536, with a cold server for each model and rung, in production's environment.

| model | sampling | cells that differ | quality: fold : v0.40.19 : neutral | ladder |
|---|---|---|---|---|
| nemotron3 | sampled (no card), so read it as a rate | 232 of 1016 | 46 : 21 : 38 | 7 tests capped at 16384; all finish at 32768 |
| gemma4:31b | greedy (card) | 78 of 1013 | 1 : 2 : 0 | all finish at 16384 |
| qwen3.8, first run | sampled (no card) | 109 of 1003 | 8 : 27 : 6 | all finish at 16384 |
| qwen3.8, second run (`r0421on2_`) | sampled (no card) | 119 of 1006 | 21 : 17 : 14 | all finish at 16384 |
| gemma4:26b-a4b | greedy (card) | 110 of 1009 | 1 : 0 : 0 | 3 tests capped at 16384; all finish at 32768 |

- **The loop gate passes.** No model leaves a test unconverged, and no test needs the third rung. At v0.40.19,
  gemma4:26b needed it once. All 27 cases end in `stop` with valid JSON on every model.
- **gemma4's quality moves are single greedy cells.**
  - 26b: `scene_single_anchored` mean IoU 0.79 → 0.97.
  - 31b: `bbox_contract_adv_real` 0.044 → 0.033, a case it already fails, and one tick of +0.005.
- **nemotron3's 46 : 21 lies inside its fold-to-fold spread:** 18 : 56, 45 : 29, 39 : 30 and 23 : 41 at v0.40.5
  to v0.40.19.
- **qwen3.8's first-run lean was a draw.** The first run leaned toward v0.40.19 (8 : 27; mean declared IoU over its
  20 box tests 0.955, against 0.960–0.963 at v0.40.13 to v0.40.19). A second sampled run of the same image leans the
  other way (21 : 17; mean declared IoU 0.960). The two runs differ in 119 of 1006 cells, with quality moves of
  24 : 15 between them: about as much as either differs from v0.40.19.

**Qwen4 (`qwen4:35b-a3b-q4_K_M`) on the fold image.**
- **v0.40.19 refuses it, as expected.** Production's image fails at load with `unknown pre-tokenizer type: 'qwen4'`.
- **The pulled GGUF's arch is `qwen4exp`.** So it takes `visionServerArgs`' default branch, as the section above
  expects: the launch has no `--image-min-tokens`, and llama.cpp logs that Qwen-VL grounding needs at least 1024.
- **`draft-mtp` starts, and llama.cpp#30860 does not reach gfx1151.**
  - llama-server gets `--spec-type draft-mtp --spec-draft-n-max 4` and builds the MTP draft context from the
    model's own head.
  - All four requests below run with no `GGML_ASSERT`.
  - Draft acceptance is 37–39% per request, with a mean accepted length of 2.5.
- **The smoke test** uses one large scene image, with think off and think on. The model was cold for the first
  request and loaded in 35.4 s.

| request | prompt tokens | prompt time | generation | result |
|---|---|---|---|---|
| describe, think off | 2072 | 3.15 s | 52.4 tok/s | `stop` |
| describe, think on | 2071 | 2.90 s | 56.7 tok/s | `stop` |
| ground 6 labels (JSON schema, norm-1000), think off | 2132 | 3.03 s | 54.7 tok/s | 6 of 6, mean IoU 0.983 |
| the same, think on | 2131 | 3.07 s | 55.2 tok/s | 6 of 6, mean IoU 0.981 |

  The image is above the 1024-token floor on its own, so this test does not exercise the missing floor. Small
  images would.
- **The registry checks only the version's numeric part.**
  - An API pull from the canary got `412: The model you are attempting to pull requires a newer version of Ollama`,
    because the stamp is `0.40.19-dynres-5-…`.
  - With upstream v0.40.21's own token flow (`server/auth.go`) and a throwaway key, changing only the version in the
    User-Agent: `0.40.21`, `0.40.21-dynres`, `0.40.21-dynres-0-g8649b83`, `0.40.21-rc0` and `0.40.22-dynres-0-g…`
    all get the manifest. `0.40.19-dynres-5-g163369c` gets the 412.
  - So once the fold is tagged `v0.40.21-dynres`, registry pulls of Qwen4 work. A build made before the tag cannot
    pull it.

**llama.cpp#33603 (#31617, in b12973).** The issue reports a ~19% HIP prompt-processing regression on gfx1151 from
`278a89cb7`.
- **The measurement:** `278a89cb7` against its parent `dd099a6bf`, each in an otherwise identical fork build, with
  `-b`/`-ub` 2048, flash attention on, and 3 alternating runs per arm.
- **The result:** on qwen3.8, qwen3.6, nemotron3 and gemma4, every text prompt from 6.7k to 38.9k tokens is within
  −1.1% to +0.3%.
- **What it does not cover:** the report's qwen4exp, `-ub 1024` and 66k prompt. Those two builds predate the `qwen4`
  pre-tokenizer, so Qwen4 itself cannot run on them.

## Open

- Apple Silicon deploys the tag on its own host. Its leg is in (#525). gfx1151 and the CUDA host serve the tag.
- Whether Qwen4 joins the served set, and its preflight rows, is the maintainer's call after the fold.
