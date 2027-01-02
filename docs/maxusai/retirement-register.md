# Retirement register: what the fork carries, and what retires it

The README's promise is that every fork delta is "offered upstream where it is upstream's to take, and deleted from
here once it lands there". This is the list that makes that checkable at each fold. One row per carried item: what
retires it, and the test that must pass before it is deleted — deletion is a change like any other and gets a gate.
Reviewed at every fold; last against upstream v0.34.3 / llama.cpp b10969 (2026-09-24). 908 retired 2026-11-04 at b11963.
The MLX stop sequences retired 2026-12-20 in the v0.40.25 fold.

## Retire now, once tested

_Nothing pending. `x/structured` moved to "Already retired" below on 2026-09-17._

## Carried until upstream converges

| item | record | retires when | test that gates deletion | status 2026-09-24 |
|---|---|---|---|---|
| **think + format, two-pass** (ADR 0004's routes-layer flow, behind `OLLAMA_FORMAT_TWO_PASS=1` since v0.34.4): the marker-stop flow (pass one stops at the think-close tag and continues textually), pass-one metrics reconstruction, the second pass pinned to pass one's truncation window, and the lower-layer hooks the v0.34.4 fold restored | ADR 0002, 0004, 0010, [0045](adr/0045-think-format-single-pass-by-default-two-pass-in-production.md) | a single pass drafts its thinking on MLX without the qwen3.5-family retention, so production can drop the switch (ADR 0045, proposed) | `leak-repro5.sh` flat on the qwen3.5 family; the drafting probe with the single pass matching P0; the MLX think-on protocol with the single pass matching two-pass's loop counts, on Metal; then the two-pass route tests go with the flow | 2026-09-28: upstream's flow is a single pass since v0.34.4, and ours is production's flow (ADR 0045) |
| **gemma4 vision on MLX through our path**, upstream's tower excluded | ADR 0021, D1-A; the D1-B spike | upstream's tower gains a per-request image budget, or the budget seam is re-grafted onto it (D1-B) | vision goldens 12b/26b/31b; the MLX think-off campaign | 1,523/−2,271 lines against upstream; D1-B not started |
| **fp32 cuBLAS accumulation for the shared Qwen-VL clip graph** (arch `qwen2vl` and `qwen25vl` — one family, two converter spellings; widened 2026-09-19) | #214, ollama#18070 | #18070 or a per-op `PREC_F32` fix lands upstream | `poison_probe`; the fp16 canary | #18070 open |
| **`903` MMQ y-tile guard**: since the v0.40.5 fold (b11669) the compile-time guard only, the `ggml_cuda_mmq_get_nbytes_y_tile()` helper and its `static_assert`s. 2026-10-13 to the fold it also carried llama.cpp#29953 as merged (`fc9ce6b9d`), backported to b11351 (#462); 2026-10-05 to 10-13 the widest padded tile; before, `get_J_max(ne12*n_expert_used)` | [#29953 material](upstream-mmq-29953-material.md); [backport record](tasks/mmq-29953-backport-b11351.md); [v0.40.5 fold record](tasks/upstream-sync-0.40.5.md) | upstream takes a guard of its own | upstream's own check covers every config table | 2026-10-16: **the backport retired** at b11669, which contains #29953. Its gate passed on CUDA: the series applies with 903 guard-only, and on sm_120a and sm_75 the tree passes every guard-page and exact-allocation run while the `J_best` and no-`ids_dst` controls fault (`tasks/mmq-0405-gate.sh`). hipcc for the guard is the ROCm host's. Upstream has no guard, so the guard is carried |
| **`801` clip node-stats meter** | #214 diagnostic | with the f32 gate above; it exists to localise that overflow | the fp16 canary under `OLLAMA_CLIP_NODE_STATS` | keep while the gate is carried |
| **`004` gemma4 budget fill** (`image_budget_fill`, `PAD_NONE`) | ADR 0008 | upstream fills to the ladder and stops letterbox-padding. Its default *limits* converged on ours (70/1120) in b10864 | `pinned_image_token_budget`, `token_ladder`, bbox conformance | limits converged; the fill is still ours |
| **`002` nemotron native-aspect dynamic resolution** | ADR 0001 | upstream leaves the fixed 512×512 canvas | `token_ladder`; nemotron bbox cells | fixed canvas in llama.cpp through b10969, where 002 applies clean; upstream's **MLX** nemotron_h is native-aspect since v0.34.3 (#17714), 1024…13312 patches, the same bounds |
| **ADR 0014's fork-local half**: `growOpeningChunk` and the all-or-nothing match for bidirectional expansions | ADR 0014 | upstream's non-causal boundary work (0.34.1) covers bidirectional expansions | `media_test.go`, the prefix-cache media tests, gemma4 multi-image cells | partly converged: `extendChunk` is upstream's |
| **MLX admission** (KV priced at the rung, per-arch headroom, refuse/clamp) and the **memory and cache limits** | ADR 0034 | upstream prices KV at admission and exposes the limits | `client_admission_test.go`, `client_budget_test.go`; the OOM ladders | upstream bounds by free memory only; it generates the limit symbols but does not call them |
| **per-model `kv_cache_type`** | ADR 0005 | upstream adds a per-model option | `llm/kv_cache_type_test.go` | one global env upstream |
| **llama-server's prompt-cache size**: `prompt_cache_ram`, per model or per request, and the vision harness's default of `0` (`vision-suite/client.py`) | ADR 0047 | upstream passes `--cache-ram`, or adds a per-model option for it | `TestAppendPromptCacheArgs`, `TestSchedNeedsReloadPromptCacheRAM`; the harness's `test_client.py::TestPromptCacheRAM` | upstream passes no `--cache-ram` (2026-10-03) |
| **scheduler fixes**: `evictAbandoned`, head-of-line, leaf `logMu` | `server/sched.go` | fixed upstream | `sched_test.go`, `sched_headofline_test.go` | fork-only |
| **the VRAM prediction leaves out weights that stay on the CPU** (`cpuInputTensorSize` in `llm/llama_server.go`), cherry-picked from ollama#19393: llama.cpp keeps the input layer in host memory, and `PredictServerVRAM` charged it to the GPU (13.4 of Qwen4-35B's 33.6 GiB, so the scheduler evicted models that fit: ollama#20334) | ollama#19393 | #19393, or another fix that leaves out `per_layer_token_embd`, lands upstream | `TestPredictServerVRAMSkipsCPUInputTensors` | #19393 open, unreviewed (2026-12-10) |
| **loaded-model memory counts every buffer** (`memoryParsingWriter` in `llm/llama_server.go`), cherry-picked from ollama#17857: a draft context or a second KV cache overwrote the first one's size, and the projector was not counted, so the scheduler believed more memory was free than was | ollama#17857 | #17857 lands upstream | the `memoryParsingWriter` tests in `llm/llama_server_test.go` | #17857 open (2026-12-10) |
| **memory is looked up under llama-server's own device names** (`runnerDeviceLogNames` in `llm/llama_server.go`), cherry-picked from ollama#20189: llama-server numbers the cards it is given from zero, so a runner given only a card other than the first logs it as `CUDA0`. Its memory was looked up under the scheduler's name, `CUDA1`, which found nothing, and the scheduler read that card as entirely free (95.0 GiB with 20.5 free on the CUDA host, #534) | ollama#20189, ollama#18349 | #20189 or #18350 lands upstream | `TestVRAMByGPUFilteredSingleDevice`, `TestRunnerDeviceLogNames`, `TestRunnerDeviceLogNamesFromDevicesEnv` | #20189 open (2026-12-15) |
| **free memory is re-read with one short process, and a second time before old values are used**: `llamaServerRefreshDevicesWithStatus` in `discover/llama_server.go`, cherry-picked from ollama#20314, and the fork's own second attempt (`refreshTimeouts` in `discover/runner.go`). One rule of #20314 is taken out: it kept a loaded model's bookkeeping for a card even when the driver had just been asked, and that number misses models loaded or unloaded since. Each reading started three processes within one 3 s deadline. When it was late, the scheduler placed the next model on values that still counted the unloaded one, and split a model that fits one GPU over two (ollama#19279) | ollama#20314, ollama#19279 | the cherry-pick: #20314 lands upstream, and there the driver's number wins too. The second attempt: upstream stops placing models on old values, by a longer or configurable deadline or otherwise | `TestGPUDevicesRefreshSkipsBootstrapServerSpawn`, `TestSameRefreshDeviceTopologyAndBackendChanges`; `runner_refresh_test.go`, with `TestGPUDevicesPrefersTheDriverOverARunnersBookkeeping` for the rule taken out; `TestWaitForVRAMRecoveryBoundsTheReadingBeforeTheUnload` | #20314 open, unreviewed (2026-12-31) |
| **the per-layer embedding table goes on a GPU that has its own memory** (`llm/per_layer_table.go`, `server/per_layer_table.go`): llama.cpp keeps `per_layer_token_embd` off the GPU, and the direct I/O forced on an integrated ROCm GPU rules out reading it from disk on demand, so it fills system RAM (13.1 GiB for Qwen4-35B, 4.4 and 5.3 GiB for gemma4 e2b and e4b). On the 96/32 GB gfx1151 host, in the same short Qwen4 test, the lowest free RAM was 5.7 GiB with the table in RAM and 21.3 GiB with it on the GPU. The scheduler places it only when it fits in free GPU memory, because a placement switches off llama-server's `--fit`; a launch that fails with it is repeated without it | gfx1151 host, 2026-12-22 | llama.cpp or upstream places the table by available memory, or reads it on demand under direct I/O | the `PerLayerTable` tests in `llm` and `server`; the `ROCm_Host model buffer size` line for Qwen4 | fork-only |
| **an integrated GPU with memory of its own waits for that memory after an unload** (`isCarvedOutROCm` and `waitForVRAMRecovery` in `server/sched.go`): upstream skips the wait for every integrated GPU, so the next model is placed on one reading taken right after the old process stops. On gfx1151 that reading ended only 4 to 62 ms after the release (measured 2026-12-31 and 2027-01-01). The wait asks the driver directly, because with one GPU every loaded runner answers from its own bookkeeping, which does not change when another one unloads | #555, gfx1151 host, 2026-12-31 | upstream waits on such GPUs too, and asks the driver when a loaded runner covers the GPU | `TestWaitForVRAMRecoveryOnAnIntegratedGPU`, `TestSchedReloadSeesTheReleasedMemoryOfAnIntegratedGPU` | fork-only |
| **capability rule: gemma4 safetensors without audio** | `server/images.go`, ADR 0021 | the gemma4-on-MLX row above retires — upstream's tower brings its audio path | `images_test.go` | fork-only. The nemotron text-only half is retired (below) |
| **gemma4 image chunk vs. batch**: the launcher's `-b N -ub N` keeps llama.cpp #28954's abort away, and since ADR 0036 the scheduler sizes the batch to the image ceiling so the non-causal chunk decodes in one piece | task doc 0.34.1, 2026-09-18 | upstream fits an image chunk to one ubatch (llama.cpp #28954's fix) or sizes ubatch to the image cap | the top-rung bbox cells at `num_batch` 1024 vs 2048; preflight `token_ladder` | #28954 open; **fixed in the fork 2026-09-18** (ADR 0036, #320): a gemma4 vision runner starts from the batch rung holding its image ceiling, measured first (no contract cost, 1.5–1.9× prefill, 31b 9 px tier 4 → 3) |
| **the drafting knob as memory mitigation** (`OLLAMA_MLX_DRAFT_UNDER_GRAMMAR=0`, deployed 2026-09-18): the MLX runner retains 0.1–0.3 GiB per image request that ends by stop under speculation (component A, grammar or not); the knob removes it for grammar requests only | task doc 0.34.1 "drafting retention"; `upstream-mlx-speculation-image-stop-retention.md` (parked) | upstream finds and frees the holder on MLX's side | the size ladder (`leak-repro5.sh`): `held − trie` flat with drafting on | reproduced, exclusions measured, no fix known |
| **transparent images composited over white** (gemma4) | ADR 0015 | upstream's gemma4 path composites; its qwen3.5 path drops alpha by RGB conversion instead, per that model's reference | gemma4 vision goldens | not converged |

## Fork tooling with no upstream counterpart

| item | retires when | status |
|---|---|---|
| `Dockerfile.gemma4budget` + `docs/maxusai/gemma4-budget-image.md` | the overlay cannot carry payload patches, and every fold has built full images since 0.32 | stale; the maintainer's call |
| `Dockerfile.applearm` + `docs/maxusai/spec/apple-silicon-build.md` | the Metal half is built another way, or dropped | held with the Metal half |
| `Dockerfile.rocm` + `scripts/build_rocm.sh` ([ADR 0042](adr/0042-rocm-images-build-on-ubuntu-rocm-images.md)) — every ROCm image stage on `rocm/dev-ubuntu-24.04` (7.2.4-complete / 10.0.0-full), never AlmaLinux | upstream builds ROCm on an image AMD still publishes and the two recipes are shown equivalent, or the maintainer lifts the rule | **until further notice** (2026-09-24); each fold diffs upstream's ROCm stages against it |
| `rocm_v10_0` presets beside `rocm_v7_2` (`llama/server/CMakePresets.json`) and ROCm 10's split runtime libraries in `llama/server/CMakeLists.txt`'s bundling regexes ([ADR 0042](adr/0042-rocm-images-build-on-ubuntu-rocm-images.md), from #359) | upstream ships a ROCm 10 preset and bundles those libraries itself | carried; the regexes match nothing on ROCm ≤ 7.2 |

## Already retired

- **two glimmer parser fixes** — retired 2026-12-29 in the v0.40.26 fold, where upstream's rewrite of the parser
  (#20855) covers both: the closing headers with thinking off (open upstream as #18687, which the fork had taken as
  written), and end tags kept out of a response that has no message header. The fork's tests for them stay in
  `model/parsers/glimmer_test.go` and pass on the new parser. What the fork adds now is `StartAnswer`
  (`model/parsers/glimmer_answer.go`), which the two-pass think+format flow needs since the rewrite.
- **stop sequences on MLX** (`stopper.go`) — retired 2026-12-20 in the v0.40.25 fold. Upstream's #20051 (v0.40.22)
  matches `stop` in the runner's detokenizer: it holds back a possible prefix, never sends the stop text, and ends with
  done reason `stop`. The fork's `TestGenerationOutputStopAndMetrics` passes on it, and that is what the two-pass
  think+format flow relies on.
- **compat patch 908** (the gemma4 FA tiling revert: the device half of llama.cpp `ce8caa6e6`, back to b10969's MMA
  configs and tile sizes for head dims 256/512) — retired 2026-11-04 on `main`, after `v0.40.13-dynres`, the last tag that
  carries it, on the maintainer's word ("retire 908 on main"). Carried since the v0.34.4 fold because the retuned tiling
  left more gemma4:26b-a4b think-on loops on CUDA: 1 against 6 at b11081 on sm_120, 1 against 4 on sm_90, 1 against 2
  at b11669. **At b11963 the gate is met:** 3 against 3, and think-off no longer favours 908 (31b 5:5, 26b 0:6, e4b
  11:29 as with:without; one greedy run per arm; [v0.40.13 fold record](tasks/upstream-sync-0.40.13.md)). Not an
  upstream bug: `ce8caa6e6` loses no precision in `test-backend-ops`, so nothing was filed. **On gfx1151** 908 is not
  inert at the code-object level: without it, `libggml-hip.so` differs in 184 device functions, all MMA flash-attention
  (`flash_attn_ext_f16`, head dims 64–576), with TILE, vec and every other kernel byte-identical. **No served model
  dispatches them:** think-off on the tag's image against the same tree minus 908 (2026-11-04, `r0413a_` vs `r0413n_`,
  production's environment) is byte-identical on nemotron3:33b-q4_K_M (0 of 1010 cells), qwen3.8:27b-q4_K_M (0 of
  1005), gemma4:31b-it-q4_K_M (0 of 1013) and gemma4:26b-a4b-it-q4_K_M (0 of 1007). So the retirement changes CUDA
  builds only.
- **`x/structured`** (ADR 0009/0013), deleted 2026-09-17 in the v0.34.1 fold on the maintainer's word, after the parity gate
  found 0 regressions against xgrammar v0.2.5 in 108 verdicts. Its one finding — `allOf` with several branches is
  permissive on xgrammar — is recorded in ADR 0033's amendment and pinned by
  `mlxrunner/xgrammar/engine_behaviour_test.go`, with the ADR 0013 bound kept there as a budget test.
- ADR 0017's mechanism (`mlx.ClaimOSThread`) — upstream's `mlxthread.Start` carries the guarantee since the 0.33.3 fold.
- ADR 0007 (gemma4 default budget 560) — superseded by ADR 0008.
- The integrated-GPU admission bound — upstream's, absorbed into `admit()` in the 0.34.1 fold.
- The nemotron text-only capability rule. Our copy lived in `server/model_list_cache.go` and went with that file in
  the 0.34.1 fold, leaving upstream's own `suppressVisionCapability` (#17060, since v0.32.9) in `images.go`; v0.34.3
  deletes that too, because nemotron_h serves vision on MLX (#17714). Nothing of ours remained to delete; the fold's
  `images_test.go` carries upstream's inverted expectation.
- gemma4's default image-token limits — upstream adopted 70/1120 in b10864; our flags still pass them, per request.
- **compat patch 906** (revert of "restore `prop.integrated` on HIP builds") — retired in the v0.34.2 fold. The patch
  carried upstream llama.cpp's own revert `d4389a4dd92`, which our b10864 payload missed by 78 minutes; b10969 ships
  it, so the source already reads `info.devices[id].integrated = false` and the patch no longer applies. Dropping it
  on that evidence is what the patch's own header asked for: "Drop this patch when the payload advances past
  d4389a4dd92." The defect it guarded — an MMQ tile-barrier race on gfx1151 producing wrong output past `n_ubatch`,
  measured here as gemma4:31b `name_bbox_mean_iou` 0.728 → 0.000 at the 1120 budget — stays fixed by upstream's code.
