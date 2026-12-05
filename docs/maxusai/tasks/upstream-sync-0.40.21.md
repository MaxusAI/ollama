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

- gfx1151 and Metal legs run on their own hosts once the CUDA image exists.
- Whether Qwen4 joins the served set, and its preflight rows, is the maintainer's call after the fold.
