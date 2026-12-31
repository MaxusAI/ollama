# TASK: fold upstream v0.40.26

Upstream [v0.40.26](https://github.com/ollama/ollama/releases/tag/v0.40.26) folds onto `main` at `2970cece9`: the
v0.40.25-dynres tag, the record of its deploy (#548) and qwen4's image minimum (#547).
- **Size:** v0.40.25..v0.40.26 is 19 commits, 197 files, +34,893/−3,512. Most of it is a native agent for `ollama run -x`
  in `cmd/`, which the server does not use.
- **Where:** branch `task/upstream-sync-0.40.26`, on the CUDA host (`ai-server/mlx-cuda`).
- **What upstream brings for this fork's servers:**
  - tool calls: blank arguments are accepted (#20595), large whole numbers are no longer rounded, and Muse Glimmer's
    tool-call parser and renderer are rewritten (#20855, #20728);
  - images reach llama-server in the order the prompt shows them, where a renderer can move messages;
  - NemoChonk follow-ups, and a fix for an MLX conversation cache that had to go back further than its neighbours;
  - an MLX runner built for CUDA refuses to start without a visible GPU.

## Status (updated 2027-01-01)

| gate | state |
|---|---|
| 1, the merge | **done**. 9 conflicted files, and two breaks that git did not flag, below. `go build`, `go vet` and `go test ./...` pass in `golang:1.26` (the MLX tests skip there; `mlxtest-0426.sh` runs them on the image) |
| 2, docs and paths | **clean** |
| 3, the patch series | **applies**: all nine patches, upstream's new one included, apply in order to a fresh b13665 (`868803eb5`) with plain `git apply`. 903 gains one line. Its compile gate passes on sm_75 and sm_120a, with the mutation firing in all five CUDA tables (`tasks/mmq-compile-0426.sh`) |
| tokenizers | **pass**: 14 served GGUFs, one per tokenizer and vocabulary, give the same token ids at b13494 and b13665 on 24,281 texts, except Muse Glimmer in 133 of them (below) |
| 903 guard-page gate | **pass** on sm_75 (5 cases) and sm_120a (10 cases), 2026-12-29: with 903 no case reads outside its buffers, in three repeats each. The two controls, each with one half of the patch taken out, still fault, so the check still catches the bug (`tasks/mmq-0426-gate.sh`) |
| 4, image | **built** in 3 h 15 min: `sync-0.40.26-fold` stamps `0.40.25-dynres-8-gadcec04`, llama-server `868803eb5`, libmlx `30cf178` (`tasks/build-0426.sh`) |
| MLX tests | **no new failure**: 1,291 top-level tests pass and 8 fail, all 8 among the 45 that failed on the v0.40.25 fold; the 37 others, all conversation-cache tests of `mlxrunner`, pass now. `TestVisionGoldenParity`, `TestVisionEndToEnd` and `TestQuantizedMatmulNativeGlobalScale` pass (`tasks/mlxtest-0426.sh`) |
| tool calls | **pass**, with two model families still rounding, as expected (below; `tasks/toolcalls-0426.sh`) |
| 5, canary and preflight | **pass**, both GPUs visible: `cuda` PASS=21 SKIP=8 and `mlx-cuda` PASS=11 SKIP=18, the counts of the v0.40.25 fold; the six token ladders and the vision compute buffers equal that fold's; the qwen2.5vl probe passes; 0 `cudaMemcpy` errors, 0 OOMs. Vision models take 11 to 80 MiB more GPU memory at load (below). Profiles `cuda-0-40-26` and `mlx-cuda-0-40-26` (`tasks/canary-0426.sh`) |
| 6, campaigns | **passes**: no answer moves, think-off or think-on (below; `tasks/gate6-0426.sh`). 1,000 JPEG OCRBench rows on five models: no failure; four score the same as v0.40.25, and Qwen4 gains from #547 (below; `tasks/jpeg-0426.sh`) |
| gfx1151 | **passes** at `adcec0472`: every gate of that host has run and nothing blocks the fold there (below) |
| Metal | to run |
| merge and tag | **done**: merged as `df0bcf30e` on 2026-12-30, on the maintainer's decision, before Metal's gates. Since the tested commit `adcec0472` only docs, preflight files, task scripts and `README.md` changed. Tagged `v0.40.26-dynres` the same day |
| deploy, CUDA | **done**: production on the CUDA host serves the tag since 2026-12-30 18:09:51 (`0.40.26-dynres-0-gdf0bcf3`), and its own preflight passes on both platforms (below). **Since 2027-01-01 08:07:47 it serves `main` past the tag** (`0.40.26-dynres-7-g9e51874`: #555, #556 and #557; from 2026-12-31 21:58:25 until then without #557), with the same preflight result, check for check (below) |
| deploy, gfx1151 | **done**: production on gfx1151 serves the tag since 2026-12-30 18:29 (`0.40.26-dynres-0-gdf0bcf3`). `rocm7-0-40-26` passes on the release image and on production, PASS=27 SKIP=5; [the 2026-12-30 decision](../amd-upgrade-gate.md#decision-2026-12-30--v04026-dynres-promoted-the-payload-moves-to-b13665). **Since 2027-01-01 08:21 it serves `main` past the tag** (`0.40.26-dynres-7-g9e51874`: #555, #556 and #557), with the same preflight result, check for check; [the 2027-01-01 decision](../amd-upgrade-gate.md#decision-2027-01-01--main-past-v04026-promoted-the-payload-stays-at-b13665) |

## Native inputs

| input | v0.40.25 fold | v0.40.26 |
|---|---|---|
| `LLAMA_CPP_VERSION` | b13494 (`22089e2be`) | **b13665** (`868803eb5`) |
| `MLX_VERSION` | `30cf178b` | unchanged |
| `MLX_C_VERSION` | `3a683463` | unchanged |

**llama.cpp b13494..b13665** is 171 commits: 4 touch `tools/mtmd`, 25 `ggml-cuda`. Those that can move what the fork
serves:

| commit | what it changes | what checks it |
|---|---|---|
| af0cdb0a1 (#35021), 517de4be6, 38551e82b, f9e6c2572 | a new engine splits text before tokenizing, with fixes for some vocabularies | token ids, old version against new (`tasks/tokenizer-parity/run.sh`, new in this fold) |
| a902b6a89 (#35117) | the exact GELU loses less precision for negative inputs | the vision cells and OCRBench |
| d2413cefa (#33995) | the CUDA mma flash-attention kernel, Turing and newer | gemma4's loop gate |
| 7e9975545 (#35055) | how mtmd hands image embeddings to the language model | the token ladders and the vision cells |
| 8f3abefc7 (#26460) | the KV cache is created again when flash attention turns out to be off | memory at load, in the canary |
| 00756dea4 (#35567) | batches with unaligned pointers skip a cuBLAS call | speed with several requests at once. Upstream reports a slowdown, fixed after this pin in b13731 (#35989) |
| 2cd6e67b0 (#35431) | a fifth CUDA MMQ config table | 903's guard, extended |

## Token ids

llama.cpp #35021 replaces the regular expressions that split text before tokenizing with an engine of its own. No gate
would have shown a change there: the token ladders count image tokens, and a scored cell only moves if its own prompt
does. `tasks/tokenizer-parity/run.sh` builds both versions for the CPU, loads vocabularies only and compares the ids of
pieces of this repo, hand-written cases and random strings by Unicode category, with special tokens parsed and not.

- **13 of 14 files are identical** on all 24,281 texts: gemma4 (both forms), qwen2.5vl, qwen3-vl, qwen3.5, qwen4,
  nemotron3 (both forms), nemotron-3.5 bolt, granite3.2-vision and three embedding models.
- **Muse Glimmer changes in 133 random strings**, all of them with the letters `İK`, the Turkish dotted capital I before a K. That
  is 517de4be6 (#35163), which upstream calls a fix of how GPT4O-type vocabularies split at a change of case.
- Two files carry architecture names that only our compat layer knows. They were loaded under upstream's name, which
  selects no other tokenizer.

## Merged cleanly, and wrong for this fork

| code | as merged | fixed |
|---|---|---|
| `llm/llama_server.go`, upstream's new error for media in a tokenized prompt | does not compile: the fork's function returns a result too | returns both |
| the rewritten Glimmer parser puts a blank line between two messages with content. The two-pass think+format flow drops the start of pass one's answer and generates it again, with the same parser | a formatted answer can start with a blank line, or with half a tag that pass one had begun | `StartAnswer` starts the parser again inside the answer. `TestGlimmerStartAnswerDropsPassOne` fails without it, in three of five cases, and `TestThinkFormatGlimmerTwoPassThinkingOn` found it |

## The merge

`git merge v0.40.26` onto `2970cece9`: 9 content conflicts.

- `mlxrunner/scheduler.go`, `runner.go`: upstream moves the loop to `(*batchScheduler).run`. The fork's panic recovery
  moves with it, and so does the drain in `Run` that lets the callers read the error. The fork's tests call the new
  method.
- `model/parsers/glimmer.go`, `glimmer_test.go`, `parsers_test.go`: upstream's. The rewrite covers both of the fork's
  earlier fixes ([retirement register](../retirement-register.md)); the fork's tests for them stay.
- `server/routes.go`: the fork's two-pass version of the chat handler, with upstream's notice to the parser that the
  token limit ended the response.
- `model/parsers/parsers.go`, `server/prompt_test.go`, `llama/compat/README.md`: both sides' additions.

`llama/compat` now has two patches numbered 002: the fork's nemotron one, and upstream's `002-vulkan-rdna2-flash-attn`,
which touches only the Vulkan backend.

## The two tool-call fixes

The maintainer left both bugs for this release. `tasks/toolcalls-0426.sh` asks for them on the built image, with
v0.40.25-dynres as the control: a replayed call with blank arguments, and an order id of 9007199254740993 (2^53 + 1) in a
generated call, over `/api/chat` and `/v1/chat/completions`.

- **Blank arguments** (ollama/ollama#20595): fixed for every model, in the OpenAI layer.
- **Whole numbers above 2^53** (ollama/ollama#20855): **fixed for some models only.** Upstream stopped the OpenAI layer from
  rounding, and the parsers of Qwen3.5 to Qwen4 and Nemotron now keep them for `number` parameters too. The gemma4 and
  qwen3-vl parsers still decode the call into floats. One call given to each parser, with no model:

| parser | `integer` parameter, v0.40.25 → fold | `number` parameter, v0.40.25 → fold |
|---|---|---|
| qwen3.5 (also qwen3.6 and qwen3.8), qwen4, nemotron-3-nano | exact → exact | rounded → **exact** |
| gemma4 | rounded → rounded | rounded → rounded |
| qwen3-vl, both parsers | rounded → rounded | rounded → rounded |

**On the image** (2026-12-29, one call each, v0.40.25-dynres → fold): blank arguments, empty or spaces, were refused with
HTTP 400 on all six models and are accepted on all six. The order id:

| model | `/api/chat`, `integer` | `/api/chat`, `number` | `/v1`, `integer` | `/v1`, `number` |
|---|---|---|---|---|
| qwen3.5:9b, qwen4:35b-a3b, nemotron3:33b, muse-glimmer:30b | exact → exact | rounded → **exact** | rounded → **exact** | rounded → **exact** |
| gemma4:e4b | rounded → rounded | rounded → rounded | rounded → rounded | rounded → rounded |
| qwen3-vl:4b-thinking | rounded → rounded | (see note) | rounded → rounded | (see note) |

Note: qwen3-vl wrote the `number` argument as `9007199254740993.` with a trailing point on both builds, so that cell says
nothing about rounding.

The rows for gemma4 and qwen3-vl are upstream's behaviour, not something the merge lost. This fold does not change it.

**No fork fix is needed.** Upstream has an open pull request for it, `ollama/ollama#20970` (2026-12-27, not reviewed yet): the
server keeps the numbers as the model wrote them, for every parser. Applied to this tree on 2026-12-29, `/api/chat` returned
the exact id for gemma4, both qwen3-vl parsers, qwen3.5, qwen4 and nemotron-3-nano, streamed or not, and the tests of
`server`, `tools`, `api`, `middleware`, `openai`, `anthropic`, `agent` and `model/parsers` passed. Two of its hunks in
`server/routes.go` need placing by hand here. **At the next fold:** check whether upstream has merged it, and if not,
decide whether to carry it.

## Gate 6 on CUDA

Fold (`sync-0.40.26-fold`) against production's image (`v0.40.25-dynres`), a cold container per model and arm.

- **Think-off: nothing moves.** gemma4 31b, 26b-a4b and e4b return byte-identical answers in all 28 tests each, 84 of 84.
- **Think-on: nothing moves.** On the full ladder 16384 → 131072, 26b-a4b and 31b return byte-identical answers and thinking
  in all 28 tests each, 56 of 56.
- **The loop gate passes, 3 against 3.** 26b-a4b does not finish `bboxm_pin_noanc_named`, `bbox_contract_box2d_1img` and
  `bbox_contract_adv_real` at 131072 on either build. They are the three repetition loops of the v0.40.25 record, with the
  same thinking. 31b finishes every test at 16384.
- In the score files only timings, `server_version` and `tag` differ. The prompt token counts are equal. No cell errored.
- The two arms did run different engines: only the fold's logs have the output buffer below.

All 412 files of the run are in `preflight-runs/gate6-0426-files`.

## 1,000 JPEGs on CUDA

The vision suite sends only PNGs, so OCRBench rows 0 to 999, all JPEG, check how a JPEG is decoded and handed to the model.
Think off, temperature 0, `sync-0.40.26-fold` against `v0.40.25-dynres`. No failed request, panic or out-of-memory error in the runs in this table.

| model | production | fold | right only on production | right only on the fold | McNemar exact p | answers that differ | token counts that differ | empty answers, production / fold | errors |
|---|---|---|---|---|---|---|---|---|---|
| gemma4:31b-it-q4_K_M | 834 of 1000 | 834 of 1000 | 0 | 0 | 1.000 | 0 | 0 | 0 / 0 | 0 |
| qwen3.8:27b-q4_K_M | 852 of 1000 | 852 of 1000 | 0 | 0 | 1.000 | 0 | 0 | 0 / 0 | 0 |
| qwen3.6:35b-a3b-q4_K_M | 879 of 1000 | 879 of 1000 | 0 | 0 | 1.000 | 0 | 0 | 0 / 0 | 0 |
| qwen4:35b-a3b-q4_K_M | 842 of 1000 | 857 of 1000 | 12 | 27 | 0.024 | 171 | 377 | 5 / 5 | 0 |
| gemma4:31b-nvfp4 | 833 of 1000 | 833 of 1000 | 0 | 0 | 1.000 | 4 | 0 | 0 / 0 | 0 |

- **Qwen4 moves because of #547, not because of the fold.** That change gives small images at least 64 tokens; it merged
  after the v0.40.25 tag, so only the fold's image has it. The prompt token count goes up on 377 rows, the number #547
  measured on Metal, and all 171 changed answers are among them: 313 → 328 right there. The other 623 rows return identical
  answers and token counts. Metal measured 313 → 330 on the same images.
- **`gemma4:31b-nvfp4` on MLX:** four answers differ in wording, each right or wrong on both builds. MLX is not
  bit-reproducible, so a few such differences are expected. MLX itself does not move in this fold.
- **The MLX model took four attempts; only the last one counts.** The first three were faults of the test setup.
  1. A cap of 34 GiB is below the 34.6 GiB the model needs, so both builds refused every request, and the script still
     ended without an error. It now stops when a model does not answer.
  2. Both builds side by side at 40 GiB each filled the card. Both logged out-of-memory errors and v0.40.25's container
     hung. On the 291 rows both had answered, 290 texts were identical and each build had 240 right.
  3. One build at a time, started in a short pause of production: a production load hung while the test was loading, and one
     request there failed after three minutes. I stopped the test.
  4. `tasks/jpeg-yield-0426.py` runs only after production has been idle for 15 minutes, stops the test container at the
     first production request, and goes on later from the last saved rows.

## The new output buffer

llama.cpp now hands an encoded image to the language model on the GPU (7e9975545, ggml-org/llama.cpp#35055), and reserves a
buffer for it at load: the model's maximum image tokens × the embedding row × 4 bytes. v0.40.25's logs have no such line. On
CUDA the canary and gate 6 logs show 11 to 80 MiB per load. gfx1151 measured 13 to 104 MiB on nine models and 512 MiB on
`qwen3-vl:30b`, whose image cap is 16384 tokens. The compute buffers did not change.

## Deploy on CUDA (2026-12-30)

On the maintainer's word, production went from `v0.40.25-dynres` to the tag `v0.40.26-dynres`:
- **Swap** (`tasks/swap-v0426.sh`): the tag's Go binary onto `sync-0.40.26-fold`, as `maxusai/ollama:v0.40.26-dynres`.
  All 5,316 payload files are hash-identical to the gated image, and `llama-server` reports `868803eb5`. No Go file
  changed since the gated image, so the binary differs only in its version stamp.
- **Container** (`tasks/deploy-v0426.sh`): production was idle, stopped 18:09:39, and the new one answered by 18:09:51. It
  sees both GPUs. Its docker settings equal the old one's except for the name and the image. The old container is kept,
  stopped, for rollback.
- **Production's own preflight** (`tasks/postdeploy-v0426.sh`, to 18:57): `cuda` PASS=21 SKIP=8 and `mlx-cuda` PASS=11
  SKIP=18, every check with the status it had in production's run on v0.40.25 and in this fold's canary. The qwen2.5vl
  poison probe passes. KV cache f16 in all 90 allocations, two-pass on, no conversation files on disk, 0 `cudaMemcpy`
  errors, 0 OOMs, no panic. Production served its normal requests while the preflight ran; none failed. Runs:
  `preflight/runs/preflight-cuda-0426-prod-gdf0bcf3.json` and its `mlx-cuda` sibling.
- **qwen3-vl keeps its image maximum** (#543): one 3840×2160 page on `qwen3-vl:4b-thinking-q4_K_M` costs 8,183 prompt
  tokens, as on v0.40.25.

## Deploys on CUDA, main past the tag (2026-12-31 and 2027-01-01)

On the maintainer's word, production went from the tag to `main` in two steps. Both builds are untagged.

| build | adds | serving since | cuda | mlx-cuda |
|---|---|---|---|---|
| `0.40.26-dynres-6-g1bb6eb2` | #555, #556 | 2026-12-31 21:58:25 | PASS=21 SKIP=8 | PASS=11 SKIP=18 |
| `0.40.26-dynres-7-g9e51874` | #557 | 2027-01-01 08:07:47 | PASS=21 SKIP=8 | PASS=11 SKIP=18 |

- #555 reads free GPU memory with one process instead of three, and tries a second time before it uses an old value. On
  2026-12-30 late readings had split `gemma4:31b-it-q4_K_M` over both GPUs, and two of 852 chat requests ran into the
  client's time limit.
- #556 puts the per-layer embedding table on an integrated GPU that has its own memory. It changes nothing on CUDA: no
  launch gets `--override-tensor`.
- #557 fixes a fault that #555 brought in, found after the first deploy.

**The fault, and why the tests before the merge missed it.** #555 carried a rule from its upstream version: a GPU that
a loaded model's runner has already answered for is not updated from the driver's reading. The runner's answer is its
own bookkeeping, which misses every model loaded or unloaded since its own load. So with two or more models loaded the
scheduler worked from an outdated number, although it had just asked the driver. The tag did not have this: there the
driver's number replaced the runner's. #555 had only been tested with one model loaded. What showed it was two "using
old values" lines in production's log after the first deploy, both in the wait after one unload.

Measured on 2026-12-31 and 2027-01-01 with `qwen2.5vl:3b-q4_K_M` and `gemma4:e2b-it-q4_K_M` loaded and one of them
unloaded, six times per build, in a throwaway container on the same GPUs:

| build | unloads after which the memory was seen to return | wait |
|---|---|---|
| the tag | 6 of 6 | 4.4 to 5.0 s |
| `g1bb6eb2` | 1 of 6 | 2.4 s in that one, otherwise the full 6.0 to 6.1 s |
| `g9e51874` | 6 of 6 | 2.2 to 2.5 s |

`gemma4:31b-it-q4_K_M` asked for at 262144 tokens beside a loaded `qwen2.5vl:3b` (one run per build): `g1bb6eb2` saw
53.0 GiB free and unloaded the small model for nothing; `g9e51874` saw 78.4 GiB, where `nvidia-smi` said 78.9 GiB, and
loaded it alongside on one GPU. Production had no client requests between the first deploy's own check and the second
deploy, so the fault cost waits and an extra unload in tests, and no failed request.

- **Swaps** (as `tasks/swap-v0426.sh`, with the tag's image as the base): `main`'s Go binary onto `v0.40.26-dynres`, as
  `maxusai/ollama:main-<stamp>`. Since the tag only `docs/`, `README.md` and Go source changed. Both source trees are
  the ones the full Go suite ran on, except for one line of docs in the second. All 5,316 payload files are
  hash-identical to the tag's image, and `llama-server` reports `868803eb5`.
- **Container** (`tasks/deploy-v0426.sh`, both times): production was idle and was down for 11 seconds. The new
  container sees both GPUs, and its docker settings equal the old one's except for the name and the image. The
  tag's container is kept, stopped, for rollback.
- **Production's own preflight** (`tasks/postdeploy-v0426.sh`; to 2026-12-31 22:33 and to 2027-01-01 08:50): every
  check has the status it had at the tag, both times. The qwen2.5vl poison probe passes. KV cache f16 in all 10
  allocations each time, two-pass on, no conversation files on disk, 0 `cudaMemcpy` errors, 0 OOMs, no panic. Runs:
  `preflight/runs/preflight-cuda-0426-prod-g1bb6eb2.json`, `preflight/runs/preflight-cuda-0426-prod-g9e51874.json` and
  their `mlx-cuda` siblings.
- **Free-memory readings during the second preflight:** none fell back to an old value and none needed a second
  try. The first deploy's preflight, the same requests, had two fallbacks. All 93 requests answered 200, and no model
  was split over both GPUs.
- **qwen3-vl keeps its image maximum** (#543): the same 3840×2160 page costs 8,183 prompt tokens both times,
  as at the tag.

## gfx1151

Reported on the pull request on 2026-12-29 (MaxusAI/ollama#549, comment 8178966790), measured at `adcec0472`:

- **Think-off:** nemotron3, gemma4 26b and 31b, and qwen3.8 have 0 differing cells of about 1,000 each.
- **Muse Glimmer moves with thinking off:** 74 of 1,010 cells. llama.cpp's move changes 73 (quality 12 better, 14 worse) and
  the Go merge 49 (6 better, 9 worse). The Go part is one space: the rewritten renderer writes `[img-0]You`, the old one
  `[img-0] You`. Upstream's tests expect no space, so it stays. Mean box overlap is 0.729 on all three images.
- **Think-on:** every test converges. gemma4 26b has 0 differing cells, 31b 22 with no quality move, qwen3.8 22 better and 18
  worse, nemotron3 32 better and 57 worse. nemotron3 is sampled, and 32 : 57 is inside that host's fold-to-fold spread
  (18 : 56 to 46 : 21, in the v0.40.25 record). CUDA's gate 6 does not run nemotron3 with thinking on.
- **Speed:** Qwen prompts are read 3 to 10% faster; gemma4 26b generates 1.3% slower; the rest is level.
- **Tool calls, 903 under hipcc and preflight** (PASS=27 SKIP=5) agree with CUDA's results.

### The details

Written by the gfx1151 host (`amd-server`, 2026-12-29).

**The setup.**
- Image: `maxusai-ollama:0.40.25-dynres-8-gadcec04-rocm7-gfx1151`, built with `Dockerfile.rocm` on
  `rocm/dev-ubuntu-24.04:7.2.4-complete` at `adcec0472`. The merged tree (`df0bcf30e`) differs from it
  only under `docs/` and in `README.md`.
- llama-server: commit `868803eb5` (b13665).
- A payload-only arm, `0.40.25-dynres-4-g9af6633`: `main` with the fold's `llama/` and `LLAMA_CPP_VERSION`, and none of
  the other changes. It is a local commit, not pushed. Its 51 native libraries are byte-identical to the fold image's,
  so gate 6 separates the Go merge from the payload.
- The canary ran in production's environment: f16 KV, flash attention on, two-pass, and two slots
  (`OLLAMA_NUM_PARALLEL=2`). It served a hard-linked clone of production's store.
- "Production" below is v0.40.25 (`0.40.25-dynres-0-geaed741`, b13494).

**Gates 3 to 5.**
- **903 under hipcc at b13665.** With all nine patches applied, `mmq.cu` compiles with no errors. The padding mutation
  fails on the guard's `static_assert` in all eleven tables, the new `volta` one among them, with no syntax errors.
  Restored, it compiles.
- **Image.** 20 of the 51 native libraries differ from production's. 801's marker is in `libmtmd`; it works when its
  variable is set and logs nothing when it is unset. The image has no Vulkan backend, so upstream's new
  `002-vulkan-rdna2-flash-attn` patch changes nothing here.
- **`rocm7-0-40-26`.** All 24 ladder values and the three prefixes are identical to `rocm7-0-40-25`'s. Preflight
  `--quality` passes with PASS=27 SKIP=5 (`runs/preflight-rocm7-0426-canary-gadcec04.json`), and extraction quality is
  1.00 on all three models. Check by check it differs from v0.40.25's run only in the version, the pin and the image
  name.

**Gate 6, the four gate models.**
- **Think-off: nothing moves.** The fold image, the payload-only arm and v0.40.25 return byte-identical responses: 28 of
  28 per model, in all three comparisons, on nemotron3:33b, gemma4:26b, gemma4:31b and qwen3.8:27b.
- **Think-on: the loop gate passes.** All 27 cases end in `stop` on every model. The fold's cells (`r0426on_`) are
  compared with v0.40.25's (`r0425on_`):

  | model | sampling | cells that differ | quality: fold : v0.40.25 : neutral | ladder |
  |---|---|---|---|---|
  | nemotron3 | sampled (no card) | 232 of 1016 | 32 : 57 : 45 | 4 tests capped at 16384; all finish at 32768 |
  | gemma4:26b-a4b | greedy (card) | 0 of 1008 | 0 : 0 : 0 | 3 tests capped at 16384; all finish at 32768 |
  | gemma4:31b | greedy (card) | 22 of 1013 | 0 : 0 : 0 | all finish at 16384 |
  | qwen3.8 | sampled (no card) | 133 of 1008 | 22 : 18 : 21 | all finish at 16384 |

  - gemma4:26b returns v0.40.25's 28 responses byte for byte, thinking included.
  - **nemotron3 leans worse, read here as sampling.** Counted per test it is 9 better and 15 worse (sign test, p = 0.31).
    It hit 71 of 138 objects; the seven earlier versions measured on this host hit 67 to 87, and v0.40.25's 84 was one
    of the best. If another host's think-on run leans the same way, it needs a second look.

**Muse Glimmer's image answers move, from two causes.** Think-off, `muse-glimmer:30b-q4_K_M-dflash`, added to the gate
because this release rewrites its renderer:

| step | responses that differ | cells that differ | quality, better : worse |
|---|---|---|---|
| production, run twice | 0 of 28 | 0 of 1009 | 0 : 0 |
| llama.cpp b13494 → b13665 | 28 of 28 | 73 of 1010 | 12 : 14 |
| the Go merge | 21 of 28 | 49 of 1010 | 6 : 9 |
| the whole fold | 28 of 28 | 74 of 1010 | 8 : 13 |

- **That the Go part is only the space is tested.** It is the one difference in all 27 prompts of the suite. With the
  space put back, the fold image returned the payload-only arm's answers byte for byte in all four tests tried.

**Speed: no regression that matters, and faster Qwen prompts.** Three cold runs per image, order alternating, with no CI
job on the host. Medians in tokens per second; "same" means the ranges of the three runs overlap:

| model | text, 8k case | text, 32k case | image prompt | generation |
|---|---|---|---|---|
| qwen3.6:35b | 1574 → 1727 (**+9.7%**) | 1197 → 1278 (**+6.8%**) | 825 → 859 (**+4.2%**) | same |
| qwen3.8:27b | 359 → 371 (**+3.4%**) | 298 → 307 (**+2.8%**) | 296 → 303 (**+2.5%**) | same |
| gemma4:26b | same | same | same | 62.2 → 61.4 (−1.3%) |
| gemma4:31b | same | same | same | same |
| nemotron3:33b | same | same | 744 → 742 (−0.3%) | same |

- The text prompts are about 9,500 and 38,000 tokens on the Qwen models and nemotron3, and 6,700 and 26,800 on gemma4.
- nemotron3's generation row is weak: production stopped after 75 and 14 tokens in two of its three runs.

**Memory: the new output buffer, model by model.** Runner VRAM after the load, in GiB:

| model | production → fold | difference |
|---|---|---|
| qwen3-vl:30b | 24.80 → 25.30 | **+512 MiB** (its cap is 16384 tokens) |
| muse-glimmer:30b | 21.82 → 21.92 | +104 MiB |
| qwen3.8:27b | 18.90 → 18.98 | +80 MiB |
| qwen2.5vl:7b | 9.01 → 9.06 | +56 MiB |
| nemotron3:33b | 25.66 → 25.70 | +36 MiB |
| qwen3.6:35b | 23.40 → 23.43 | +32 MiB |
| qwen4:35b-a3b | 23.23 → 23.26 | +32 MiB |
| gemma4:31b | 27.33 → 27.35 | +25 MiB |
| glm-ocr | 5.15 → 5.17 | +24 MiB |
| gemma4:26b | 20.15 → 20.16 | +13 MiB |

- The difference is the same after one 3840×2160 image, and that image counts the same tokens on both, on all ten models.
- Peak host memory during a load changes by −0.01 to +0.09 GiB.

**Tool calls.** `tasks/toolcalls-0426.py` on five models (qwen3.8, gemma4:26b, nemotron3, qwen3-vl:30b, Muse Glimmer):

| check | production | the fold |
|---|---|---|
| blank arguments | 10 of 10 HTTP 400 | 10 of 10 HTTP 200 |
| 9007199254740993 kept exactly | 3 of 20 | 12 of 20 |

The 8 that still round are gemma4:26b and qwen3-vl:30b, as the parser table above says. The other three are exact in
every case, and so is Qwen4, which ran on the fold only.

**Qwen4 (`qwen4:35b-a3b-q4_K_M`).** The same speed as production on the four tasks of #546, between −0.5% and +1.9%, and
every task's ranges overlap. The draft model works, there is no `GGML_ASSERT`, and llama-server gets
`--image-min-tokens 64` (#547). One large scene image, all four requests ending in `stop`:

| request | prompt tokens | result |
|---|---|---|
| describe, think off | 2072 | `stop` |
| describe, think on | 2071 | `stop` |
| ground 6 labels (JSON schema, norm-1000), think off | 2132 | 6 of 6, mean IoU 0.984 |
| the same, think on | 2131 | 6 of 6, mean IoU 0.959 |
