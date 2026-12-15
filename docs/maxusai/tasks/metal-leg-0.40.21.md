# TASK: the Metal leg of v0.40.21 (Apple Silicon, mlx-metal and metal)

Claimed by the Metal host (`macbook-pro-m5-max-128GB/mlx-metal`) on 2026-12-05, at the maintainer's word. Status:
**gates 1–12 done**: production serves the tag `v0.40.21-dynres` since 2026-12-10 17:53
([the deploy](upstream-sync-0.40.21.md#deploy-on-apple-silicon-2026-12-10)).
The profiles `mlx-metal-0-40-21` and `metal-0-40-21` are in `preflight/expectations.toml`.

The fold (#523, branch `task/upstream-sync-0.40.21`) merged upstream v0.40.21 at `163369cb0`. Its pins are llama.cpp
b12973, MLX `6a4891e5` and MLX-C `a26f2d58`. Apple Silicon still serves `0.40.16-dynres-0-gd50a283` (llama.cpp
b12177, MLX `54a70511`, MLX-C `57731b00`). **It skipped v0.40.19**, so this leg gates v0.40.19 and v0.40.21 together.
That includes #517's port of the fork's MLX runner onto upstream's batch scheduler, which has never run on Metal.

## Scope

- **One leg for two folds.** It writes no `-0-40-19` Metal profiles: Apple Silicon never serves b12734 or MLX
  `fc344c98`. The v0.40.13 leg set the same precedent when it skipped v0.40.5.
- **Not repeated here:** the merge, 903's CUDA and hipcc gates, and the CUDA image. Those belong to the CUDA and ROCm
  hosts.
- **Only Metal can do these:**
  - the native macOS build at the new pins;
  - the MLX Go tests against a real libmlx;
  - the `mlx-metal-0-40-21` and `metal-0-40-21` profiles;
  - the runner port on Metal, including the automatic slot count (since v0.40.19, `OLLAMA_NUM_PARALLEL` defaults to
    0, and only on Metal does MLX then pick up to 8 slots from free memory);
  - Molmo 3, which upstream supports on Apple silicon only;
  - Qwen4 on MLX (below).
- **Run-local profiles until the profiles are committed.** The fold's builds stamp `0.40.19-dynres-N`, which no Metal
  profile claims. Preflight runs against a run-local copy of `expectations.toml` that admits the interim stamp, as
  the v0.40.16 leg did.

## Gates

| # | gate | power |
|---|---|---|
| 1 | Metal toolchain probe (`__METAL_VERSION__`), disk (194 GiB free; the two Qwen4 tags need 67.9 GiB), pinned python | — |
| 2 | native build at the fold head in a detached worktree (`CLEAN_DEPS=1`), payload proof | — |
| 3 | `go test ./mlx/... ./mlxrunner/... -p 1`, `OLLAMA_VISION_E2E=1`: the ported runner's first real-libmlx run on Metal | any |
| 4 | an APFS clone of production's store; a rollback check to the outgoing build | any |
| 5 | ladders for `mlx-metal-0-40-21` and `metal-0-40-21` | any |
| 6 | preflight `--quality` on both; the deploy smoke; #517's runner checks (two-pass format cells, the `num_ctx` ladder and truncation, `draft_num_predict`, a forced OOM) | any |
| 7 | slots: the stage with `OLLAMA_NUM_PARALLEL` unset (automatic) and at 1. Record the slot count MLX picks, and whether the plist should name one, because production's plist sets none | any |
| 8 | gemma4 on MLX after #20054 (11149476d): the goldens, the ladders and 004's budget fill, against ADR 0008 | any |
| 9 | the think-off A/B: seven cells plus OCRBench v1 rows 0–199. A is production's `0.40.16-dynres-0-gd50a283`, B is the fold; same clone, same suite tree, same power mode | low or high, one per pair |
| 10 | Molmo 3 on MLX: load, and one grounding request | any |
| 11 | Qwen4 checks Q1–Q8 (below) | any |
| 12 | deploy: the maintainer's call, after the tag | — |

Think-on is the maintainer's call, as it was for v0.40.13 and v0.40.16.

## Qwen4 on Metal

v0.40.21 serves Qwen4-35B-A3B on MLX through `mlxrunner/model/qwen4_exp`, **text only**: it registers no vision
module. On the GGUF path, llama.cpp runs the vision tower as Qwen3-VL's. Upstream reports four open bugs in that MLX
code, all on Apple silicon.

**Models.** Both tags are pulled only with the maintainer's OK, into the clone store:

| tag | engine | registry manifest (read 2026-12-05) |
|---|---|---|
| `qwen4:35b-a3b-nvfp4` | MLX | 1,477 layers, 33.43 GiB |
| `qwen4:35b-a3b-q4_K_M` | llama.cpp (Metal) | 4 layers, 34.44 GiB, projector included |

If the registry refuses the fold's interim stamp (the model requires 0.40.21), pull with a Go-only build of
upstream's `v0.40.21` tag made here. That needs no binary download.

| check | what | probe | pass |
|---|---|---|---|
| Q1, load and admission | [ollama#20177](https://github.com/ollama/ollama/issues/20177): the client's load check counts the 128 host-backed PLE shard layers (10.7 GiB) that `ple_host.go` maps from disk and keeps off the device | load the nvfp4 tag at the default context; read the client's required figure, the scheduler's admission price (#276), and MLX's active memory after load | loads on 128 GiB; the overcount is recorded |
| Q2, QSA past `indexer_budget` | [ollama#20173](https://github.com/ollama/ollama/issues/20173): Apple's Metal compiler aborts building `indexed_block_attention_mma` once an attention step has 6+ query rows past 2,048 tokens (M2, macOS 26.1) | prompts of ~2,100 and ~8,000 tokens, think off; a long answer with MTP drafting that crosses 2,048 tokens of context; each with slots automatic and at 1 | HTTP 200 and `done_reason` as requested; no runner restart; a `speculative decode stats` line in the drafted case; no new `MTLCompilerService` report in `~/Library/Logs/DiagnosticReports` |
| Q3, PLE row ID | [ollama#20175](https://github.com/ollama/ollama/issues/20175): one panic in the PLE lookup, `Qwen PLE row ID -1081590231 outside [0,160003584)`. That number is the bit pattern of the float32 −1.064, while the hashes are int64 and cannot go negative, so the lead is a buffer read after reuse, not a hash overflow. A fix is being proposed separately | a soak: mixed prompt lengths and prefix-cache hits and near-misses, `qwen3.6:35b-a3b-nvfp4` loaded beside it (`OLLAMA_MAX_LOADED_MODELS=2`), slots automatic, `OLLAMA_DEBUG=1`; then the fix's own test | zero `Qwen PLE row ID` panics over the soak. A reproduction is a finding, and nothing goes upstream until it is replicated and fixed |
| Q4, prefix-cache growth | [ollama#19891](https://github.com/ollama/ollama/issues/19891): snapshots paged out but never evicted, about 0.6 GiB per distinct prompt. v0.40.21's d0e848237 now keeps restore points unless memory is short | 15 distinct ~10,000-token prompts that diverge at token 2, `OLLAMA_DEBUG=2`; record the `/api/ps` size, trie `paged_out` and the snapshot count per prompt | recorded. Growth with no eviction is a finding for the deploy decision |
| Q5, config spelling | [ml-explore/mlx-lm#2128](https://github.com/ml-explore/mlx-lm/pull/2128): transformers saves Qwen4's attention layers as `indexed_attention`; `qwen4_exp/config.go:139` accepts only `linear_attention` and `full_attention` | a unit test that loads a config with `indexed_attention` layer types | the test records today's refusal. A one-line mapping is the fix, if the maintainer wants it in the fork |
| Q6, an image on MLX | the MLX path has no vision module | an image request to `qwen4:35b-a3b-nvfp4` | a clean 4xx with a message, not a crash and not a silently dropped image. Recorded until the vision port lands (`tasks/qwen4-mlx-vision.md`) |
| Q7, an image on Metal GGUF | Qwen4 vision through llama-server on Metal; `qwen4exp` gets no image-token floor (fold record, "Qwen4 on this fork") | one image request, then the seven-cell vision suite think-off; record `prompt_eval_count` | answers; the cells are the baseline the MLX vision port must meet |
| Q8, reasoning effort | upstream #20178 (merged) advertises only Qwen4's effort levels; #20185 (open) accepts `off` | `think` true and false, and each effort level, on both engines | answers in every mode; `off` recorded as upstream leaves it |

## Results

Every GPU step ran on the fold's native build `0.40.19-dynres-7-g26a3229` (`26a3229f8`; MLX `6a4891e5`, llama.cpp
b12973) on a `:11437` stage against the APFS clone `~/.ollama/models-mlx-fold0421`, in production's environment, with
production idle for 15 minutes before each step. The fold's later commits, to `354006682`, change only
`mlxrunner/grounding_image_test.go`, docs and preflight data, so the measurements stand for its head.

The results of 2026-12-05 are posted in full on #525 (the "Metal leg of v0.40.21" comment, which numbers the gates
differently); in short, by this record's numbers:

| gate | result |
|---|---|
| 3 | 2,671 passed, 2 failed, both attributed on #523: `TestEncoderBlocksMatchWhole` is upstream's, `TestMolmoGroundedChunkedPrefill` is ADR 0014 against upstream's new fixture, refitted in `1b2504d8d` |
| 5 | all eight ladders byte-identical to the 0-40-16 profiles |
| 6 | preflight `mlx-metal-0-40-21` PASS=26 SKIP=20, `metal-0-40-21` PASS=10 SKIP=22 (run-local profiles; the run files are in `preflight/runs/`); the deploy smoke 4/4 |
| 9 | think off, A production `0.40.16-dynres-0-gd50a283` against B the fold: JSON valid 189/189 on both, contract 111 → 112 of 140, label hits 679 → 685 of 840; OCRBench v1 rows 0–199 `gemma4:31b-nvfp4` 173 → 175, `gemma4:31b-it-q4_K_M` 171 → 171 |
| 11 | Q1–Q8 run without a panic or a Metal compiler failure; #20175 did not reproduce in 6,000 soak requests |

#517's runner checks ran live on 2026-12-10 (gate 6, below).

### Gate 6: #517's runner checks, live (2026-12-10)

`r517checks.py` on the fold build, under `step-r517.sh` and `step-r517-oom.sh`: the `num_ctx` ladder and ADR 0050's
cuts and refusals on `qwen3.6:35b-a3b-nvfp4`; stop sequences, the held stop prefix and the two-pass think+format cells
on `gemma4:26b-nvfp4` and `qwen3.6:35b-a3b-nvfp4`; `draft_num_predict` on `gemma4:26b-nvfp4`, which drafts with its
MTP head. The gemma4 MLX vision goldens, the fifth item on #517's list, passed in gate 3.

**The forced OOM is emulated inside the stage's processes.** `OLLAMA_MLX_MEMORY_LIMIT` cannot force one on Metal: the
runner applies it only off Metal (`configureMemoryLimit`), and MLX's Metal allocator does not enforce its memory limit.
It throws only on a buffer over `maxBufferLength`, on its resource count, or when `newBuffer` returns nil
(`backend/metal/allocator.cpp`). `tools/allocfail/allocfail.dylib`, loaded with `DYLD_INSERT_LIBRARIES` by
`stage-alloc.sh`, makes `-[MTLDevice newBufferWithLength:options:]` return nil for requests of
`ALLOCFAIL_MIN_BYTES` or more while a sentinel file exists. MLX then throws `[malloc] Unable to allocate`. Nothing is
allocated and the GPU never sees the request. The output, verbatim:

```
=== numctx
PASS ladder num_ctx=4096: HTTP 200, /api/ps context_length [4096], runners started 1
PASS ladder num_ctx=8192: HTTP 200, /api/ps context_length [8192], runners started 1
PASS ladder num_ctx=16384: HTTP 200, /api/ps context_length [16384], runners started 1
PASS reference: the long prompt fits 16384: HTTP 200, 11246 prompt tokens
PASS generate over 4096: token cut: HTTP 200, 2050 of 11246 prompt tokens served, done_reason stop, answer 'Orrin-419'
PASS generate over 4096 with truncate:false refused: HTTP 400: '{"error":"input length (11246 tokens) exceeds the context length (4096 tokens) set by num_ctx and truncate is off; shorten the prompt or raise num_ctx"}'
PASS generate over 4096 with shift:false refused: HTTP 400: '{"error":"input length (11246 tokens) exceeds the context length (4096 tokens) set by num_ctx and shift is off; shorten the prompt or raise num_ctx"}'
PASS chat over 4096: oldest turns dropped: HTTP 200/200, 12108 prompt tokens at 16384, 3056 at 4096, answer '42'
PASS chat with an image over 4096 refused: HTTP 400: '{"error":"input length (12274 tokens) exceeds the context length (4096 tokens) set by num_ctx; a prompt with images cannot be truncated, so shorten the prompt or raise num_ctx"}'
PASS num_ctx 400000 is capped at the model's maximum: HTTP 200, /api/ps context_length [262144]
PASS num_predict capped at the window: HTTP 200, prompt 3077 + generated 1019 = 4096 against 4096, done_reason length
r517 numctx: 11 pass, 0 fail
=== stop
PASS stop, a stop inside the text, whole: HTTP 200, done_reason stop, text 'o, three, four, five, six, seven, eight, nine, ten, eleven, '
PASS stop, a held prefix at the end, whole: HTTP 200, done_reason stop, text 'een, fifteen, sixteen, seventeen, eighteen, nineteen, twenty'
PASS stop, a stop inside the text, streamed: HTTP 200, done_reason stop, text 'o, three, four, five, six, seven, eight, nine, ten, eleven, '
PASS stop, a held prefix at the end, streamed: HTTP 200, done_reason stop, text 'een, fifteen, sixteen, seventeen, eighteen, nineteen, twenty'
PASS two-pass think+format, gemma4:26b-nvfp4, whole: HTTP 200, JSON True, thinking 577 chars, eval_count 218 over 0 chunks, done_reason stop, content '{\n  "colors": [\n    "Red",\n    "Green",\n    "Blue"\n  ]\n}'
PASS two-pass think+format, gemma4:26b-nvfp4, streamed: HTTP 200, JSON True, thinking 600 chars, eval_count 224 over 184 chunks, done_reason stop, content '{\n  "colors": [\n    "Red",\n    "Green",\n    "Blue"\n  ]\n}'
PASS two-pass think+format, qwen3.6:35b-a3b-nvfp4, whole: HTTP 200, JSON True, thinking 2996 chars, eval_count 811 over 0 chunks, done_reason stop, content '{\n  "colors": ["Red", "Green", "Blue"]\n}'
PASS two-pass think+format, qwen3.6:35b-a3b-nvfp4, streamed: HTTP 200, JSON True, thinking 3179 chars, eval_count 903 over 739 chunks, done_reason stop, content '{\n  "colors": [\n    "Red",\n    "Green",\n    "Blue"\n  ]\n}'
r517 stop: 8 pass, 0 fail
=== draft
PASS draft_num_predict=unset: HTTP 200, eval_count 250, stats lines 1, max_draft [6], drafted [196]
PASS draft_num_predict=0: HTTP 200, eval_count 250, stats lines 0, max_draft [], drafted []
PASS draft_num_predict=2: HTTP 200, eval_count 250, stats lines 1, max_draft [2], drafted [165]
PASS draft_num_predict=8: HTTP 200, eval_count 250, stats lines 1, max_draft [5], drafted [198]
r517 draft: 4 pass, 0 fail
=== oom (ALLOCFAIL_MIN_BYTES=1 MiB)
PASS load with allocfail loaded and unarmed: HTTP 200, 2 processes report ALLOCFAIL ready
PASS armed: the long prefill fails promptly after a refused allocation: HTTP 500 after 0.0s: {"error": "{\"error\":\"mlx runner aborted: mlx: [malloc] Unable to allocate 3932160 bytes. at /opt/github/MaxusAI/ollama/.claude/worktrees/rel-0421/build/_deps/mlx-c-src/mlx/c/transforms.cpp:73\\n\\nmlx worker stack:\\n
PASS armed: the short request admitted beside it is answered or failed, never left hanging: HTTP 500 after 0.4s: {"error": "{\"error\":\"mlx runner failed: panic: mlx: [malloc] Unable to allocate 1048576 bytes. at /opt/github/MaxusAI/ollama/.claude/worktrees/rel-0421/build
PASS disarmed: the next request loads a fresh runner and answers: HTTP 200 after 1.0s, runners started 1, response 'OK.'
  2 allocations refused; runner log: ['time=2026-12-10T08:38:48.803+10:00 level=ERROR source=runner.go:703 msg="Recovered a panic while evaluating a request; stopping the runner" error="mlx: [malloc] Unable to allocate 3932160 bytes. at /o', 'Error: mlx runner aborted: mlx: [malloc] Unable to allocate 3932160 bytes. at /opt/github/MaxusAI/ollama/.claude/worktrees/rel-0421/build/_deps/mlx-c-src/mlx/c/transforms.cpp:73', 'panic({0x10613a2c0?, 0x1d0a50292400?})', '\truntime/panic.go:859 +0x120']
r517 oom: 4 pass, 0 fail
=== oom2 (ALLOCFAIL_MIN_BYTES=2 MiB)
PASS load, unarmed: HTTP 200
PASS armed mid-decode: the decoding caller gets the error, not a hang or a normal finish: HTTP 500 after 1.6s: {"error": "{\"error\":\"mlx runner aborted: mlx: [malloc] Unable to allocate 3932160 bytes. at /opt/github/MaxusAI/ollama/.claude/worktrees/rel-0421/build/_deps/mlx-c-src/mlx/c/transforms.cpp:73\\n\\n
PASS armed mid-decode: the new request gets the error: HTTP 500 after 0.1s: {"error": "{\"error\":\"mlx runner aborted: mlx: [malloc] Unable to allocate 3932160 bytes. at /opt/github/MaxusAI/ollama/.claude/worktrees/rel-0421/build/_deps/mlx-c-src/mlx/c/transforms.cpp:73\\n\\n
PASS one recovered panic stopped the runner: 1 'Recovered a panic' lines, 1 refused allocations
PASS disarmed: the next request loads a fresh runner and answers: HTTP 200 after 1.1s, runners started 1
r517 oom2: 5 pass, 0 fail
```

- **`draft_num_predict` unset is not capped, by design.** The server sends -1 when neither the request nor the
  Modelfile sets it (`requestDraftLimit`: "an MLX model's drafter is part of the model, so unset is not 'off'"), so
  upstream's depth controller ran free and reached 6. API's default of 4 does not reach the MLX runner. Set, it caps:
  2 held at 2, and 8 stayed under 8.
- **The OOM threshold matters.** At allocfail's default of 64 MiB nothing was refused. A 12k-token prefill grows the
  KV cache in blocks of about 1 MiB and reuses MLX's buffer cache, and its largest new buffer was 3.75 MiB.
- **The 2 MiB `oom2` run is the bystander test.** The first request was admitted and decoding 1.5 s before the
  sentinel was armed, and its own allocations (about 1 MiB) passed. The second request's prefill allocation was
  refused. One recovered panic stopped the runner, and both callers got the same error. In the 1 MiB `oom` run the
  second request arrived after the runner had stopped, so it tested a reload under the armed allocator, not a
  bystander, whatever its line says.
- **A request that races the runner's death gets the dead runner's port.** In a 1 MiB `oom2` run the decoding request
  failed on its own allocation first. The request sent just after got HTTP 500 `Post "http://127.0.0.1:65389/v1/tokenize":
  dial tcp 127.0.0.1:65389: connect: connection refused`, not a fresh runner; the request after that loaded one. That is
  the server's scheduler, not #517's runner code, and it is not checked against upstream.

### Gate 7: slots (2026-12-08)

`step-g7-slots.sh`: a fresh stage per cell, nothing else loaded, one load request, then four think-off requests at
once (`num_predict` 200, temperature 0). One burst per cell: this is capacity, not throughput, and drafting makes the
timing wall-clock driven.

| model | `num_ctx` sent | served context | slots, unset | four requests at once, unset / `=1` | peak memory, unset / `=1` |
|---|---|---|---|---|---|
| `gemma4:12b-nvfp4` | none | 262144 | 2 | 6.9 s / 12.2 s | 7.49 GiB / 7.41 GiB |
| `gemma4:12b-nvfp4` | 16384 | 16384 | 8 | 5.4 s / 12.5 s | 8.13 GiB / 7.41 GiB |
| `gemma4:26b-nvfp4` | none | 262144 | 1 | 8.5 s / 9.0 s | 16.50 GiB / 16.41 GiB |
| `gemma4:26b-nvfp4` | 16384 | 16384 | 8 | 6.7 s / 8.8 s | 16.69 GiB / 16.51 GiB |
| `gemma4:31b-nvfp4` | none | 262144 | 1 | 44.5 s / 38.2 s | 18.12 GiB / 17.83 GiB |
| `gemma4:31b-nvfp4` | 16384 | 16384 | 4 | 15.8 s / 33.5 s | 18.55 GiB / 18.12 GiB |
| `qwen3.6:35b-a3b-nvfp4` | none | 262144 | 2 | 9.3 s / 13.4 s | 21.04 GiB / 20.65 GiB |
| `qwen3.6:35b-a3b-nvfp4` | 16384 | 16384 | 8 | 9.1 s / 14.0 s | 21.37 GiB / 20.65 GiB |
| `qwen3.8:27b-nvfp4` | none | 262144 | 1 | 34.1 s / 35.1 s | 18.98 GiB / 18.12 GiB |
| `qwen3.8:27b-nvfp4` | 16384 | 16384 | 8 | 13.3 s / 24.8 s | 23.53 GiB / 18.84 GiB |
| `qwen4:35b-a3b-nvfp4` | none | 262144 | 1 | 11.8 s / 13.4 s | 23.26 GiB / 23.26 GiB |
| `qwen4:35b-a3b-nvfp4` | 16384 | 16384 | 1 | 12.4 s / 12.8 s | 23.23 GiB / 23.23 GiB |

- **What MLX picks depends on `num_ctx`.** A request with no `num_ctx` is served the model's trained context (262144),
  and the runner sizes every slot for it: 1 or 2 slots. At 16384 it picks 8, except `gemma4:31b-nvfp4` (4).
  `qwen4:35b-a3b-nvfp4` always gets 1: its architecture has no KV rule, so `fullContextBytes` is 0
  (`mlxrunner/parallel.go:43`).
- **Where it picks more than one slot, the four requests finish together**, in 1.3–2.3x less time than at
  `OLLAMA_NUM_PARALLEL=1` at 16384. The extra peak memory for this burst is at most 4.7 GiB (`qwen3.8:27b-nvfp4`).
- **Recommendation: leave the plist without `OLLAMA_NUM_PARALLEL`.** The runner caps its own slots by the headroom it
  sees at load (full-context bytes × slots ≤ headroom − 4 GiB), and falls back to 1 by itself. Two limits, read from
  the code and not measured here: the headroom is read once, at load, so a model loaded later is not charged for an
  earlier one's unused slots; and the server's admission (`mlxrunner/client.go`, `needFor`) prices one `num_ctx`
  window of KV, not one per slot. On a shared host this matters only when several models are loaded and each runs
  many long requests at once.

### Gate 8: gemma4 image budgets after #20054 (2026-12-08)

The fold keeps the fork's gemma4 MLX sizing (`llm.BudgetFillSize`, ADR 0008) and does not take #20054's declared-budget
floor: `process_image.go` stays deleted (the fold record's resolution). It would not apply anyway: every gemma4 MLX
checkpoint in the store declares `vision_soft_tokens_per_image` 280 (or nothing), and #20054 acts only above 280.

- **At the default ceiling**, the gate 9 cells already agree: on all seven models, A and B send the same inputs and
  get the same `prompt_eval_count` on all 27 image cases.
- **Below it**, `step-g8-budget.sh` swept `image_max_tokens` (default, 1120, 560, 280, 140, 70) with
  `probe_mlx_image_budget.py` on a 2048×1152 image (scaled down) and a 640×480 one (scaled up by 004's budget fill),
  on both arms. The verdict, verbatim:

```
gemma4:12b-nvfp4         nasa_2048x1152.png   B=[1122, 1122, 549, 286, 142, 88] A=same live
gemma4:12b-nvfp4         nasa_640x480.png     B=[1086, 1086, 562, 288, 152, 85] A=same live
gemma4:26b-nvfp4         nasa_2048x1152.png   B=[1122, 1122, 549, 286, 142, 88] A=same live
gemma4:26b-nvfp4         nasa_640x480.png     B=[1086, 1086, 562, 288, 152, 85] A=same live
gemma4:31b-it-q4_K_M     nasa_2048x1152.png   B=[1122, 1122, 549, 286, 142, 88] A=same live
gemma4:31b-it-q4_K_M     nasa_640x480.png     B=[1086, 1086, 562, 288, 152, 85] A=same live
gemma4:31b-nvfp4         nasa_2048x1152.png   B=[1122, 1122, 549, 286, 142, 88] A=same live
gemma4:31b-nvfp4         nasa_640x480.png     B=[1086, 1086, 562, 288, 152, 85] A=same live
gate 8 budget sweep: PASS (16 sweeps, 0 problems)
```

### Gate 10: Molmo 3 (2026-12-09)

`molmo3:8b` (the same manifest as `molmo3:8b-nvfp4`, `9c37a5734599`) was pulled into the clone with the maintainer's
OK. Every registry layer is on disk. `step-g10-molmo.sh` on the fold build: a plain description of
`visimgs/scene_hd.png`, then one "Point to …" request with `format: "json"` (upstream's grounding document) per shape,
scored as a point inside that shape's ground-truth box. Its output, verbatim:

```
describe: wall=8.7s prompt_eval_count=1204 eval_count=76 done_reason=stop error=None
  'The image features a light gray background with six distinct shapes, each labeled with a different word. The top row consists of a red rectangle labeled "Anchor," a blue oval labeled "Beacon," and a green rectangle labeled "Cipher." The bottom row includes an orange circle labeled "Dynamo," a purple'
point ANCHOR : wall=3.9s points=[(277, 261)] box=[140, 160, 420, 360] HIT text='<points id="1">red rectangle labelled anchor</points>'
point BEACON : wall=2.9s points=[(757, 226)] box=[620, 120, 900, 330] HIT text='<points id="1">blue ellipse labelled beacon</points>'
point CIPHER : wall=3.5s points=[(1323, 302)] box=[1150, 180, 1500, 420] HIT text='<points id="1">green rectangle labelled cipher</points>'
point DYNAMO : wall=2.9s points=[(351, 731)] box=[220, 600, 480, 860] HIT text='<points id="1">orange ellipse labelled dynamo</points>'
point EMBER  : wall=2.9s points=[(900, 784)] box=[760, 640, 1040, 920] HIT text='<points id="1">purple rectangle labelled ember</points>'
point FALCON : wall=3.5s points=[(1523, 754)] box=[1350, 620, 1720, 880] HIT text='<points id="1">teal ellipse labelled falcon</points>'
gate 10 grounding: 6/6 points inside their shape's box; PASS
```

- **MLX picked 4 slots** for the model's 16384-token context.
- **The server's admission prices Molmo 3's weights only:** `MLX admission is pricing weights only: no KV rule for
  this architecture` (`Molmo3ForConditionalGeneration`), as for Qwen4. Unlike Qwen4, the runner knows the KV shape
  (`full_context_bytes` 5.1 GB per slot), so admission charges none of the KV that its 4 slots can use.
- **Molmo 3 sizes images itself.** Every image request logs `model does not honour the image-token budget; using its
  own defaults`, so `image_min_tokens` and `image_max_tokens` do nothing for it.

`macbook-pro-m5-max-128GB/mlx-metal`
