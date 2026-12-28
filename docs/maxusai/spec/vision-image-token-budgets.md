# SPEC: vision image-token budgets

MaxusAI-fork specification. Status: **implemented** on both maintained lineages
(fork `main`, `release/0.32.1-dynres`). Written 2026-08-02.

Normative contract for how many visual tokens an image costs and who decides it.
Measured costs per arch and size live in
[vision-token-budget-measurements.md](../vision-token-budget-measurements.md); the
mechanism analysis is in
[vision-token-budgets-by-arch.md](../vision-token-budgets-by-arch.md); the decisions
are [ADR 0001](../adr/0001-nemotron-vision-dynamic-resolution.md) and
[ADR 0003](../adr/0003-vision-image-token-budget-policy.md).

## 1. Where the budget is decided

**B1 — Budgets are launch-time.** `visionServerArgs(modelArch, opts)` contributes
`--image-min-tokens` / `--image-max-tokens` to the llama-server process command line
when the runner starts. Budgets are therefore a property of the **loaded runner**, not
of a request.

**B2 — Budgets are endpoint-independent.** Because of B1, `/api/chat`,
`/api/generate` and every `/v1` endpoint MUST observe identical per-image costs for
the same model and image. Measurements taken through one endpoint are valid for all.
(Verified: nemotron3 + dynres, 1920×1080 image, `prompt_eval_count` 2061 on both
`/api/generate` and `/api/chat`.)

**B3 — Budget options are Runner options.** `ImageMinTokens` / `ImageMaxTokens`
changes reload the runner **when they change the flags it is launched with**.
Clients MUST expect a reload when they vary the *effective* budget per request,
and MUST NOT rely on one otherwise: the scheduler compares the resolved bounds
(`llm.ResolvedImageTokenBudget`), so naming an arch's own defaults explicitly —
which for a non-gemma4 arch is what the unset sentinel already resolves to — or
varying the options on an arch whose vision flags ignore them keeps the loaded
runner. See [ADR 0016](../adr/0016-reload-on-resolved-vision-flags.md).

**B4 — Two sides must agree.** A flag only has effect if the loaded projector calls
`set_limit_image_tokens()` and consumes it. Adding an arch to `visionServerArgs`
is **half** the change; the other half belongs to llama.cpp (upstream or a
`llama/compat` patch). An arch whose projector ignores the flags MUST NOT be given
them, so the API does not advertise a knob that does nothing — with the deliberate
exception in B5.

**B5 — Forward-compatible flags are permitted where a lineage patch makes them
live.** `nemotron_h_omni` receives budget flags on every maintained lineage: both
currently carry `llama/compat/002-llama-cpp-nemotron-dynres.patch`, which consumes
them. Against a pristine `llama/` (upstream stock, or `main` between `5ad093b0` and
`2487dd56`) llama-server still parses them but the projector ignores them and the cost
is a structural 256/image. Whether the flags are live is therefore a property of the
payload, not of the arch — recorded in the table rather than silently tolerated.

## 2. Per-architecture contract

| `modelArch` | flags | effective budget | consumed by |
|---|---|---|---|
| `gemma4` | max from `api.Options`, defaults **70 / 1120** ([ADR 0008](../adr/0008-gemma4-budget-fill-restores-1120.md)); min is a no-op on the 004 payload | ladder rung ≤ max, grid fills it | gemma4v projector + `llama/compat/004` budget-fill (snap to ladder, scale up/down, `PAD_NONE`) |
| `qwen2vl`, `qwen25vl`, `qwen35`, `qwen35moe` | `--image-min-tokens 1024 --image-max-tokens 4096` (fixed) | 1,024 … 4,096 | `PROJECTOR_TYPE_QWEN3VL` (`QWEN2VL`/`QWEN25VL` for the first two), `set_limit_image_tokens(8, 4096)` with the floor raised |
| `qwen3vl`, `qwen3vlmoe` | `--image-min-tokens 1024 --image-max-tokens 16384` (fixed) | 1,024 … 16,384 | `PROJECTOR_TYPE_QWEN3VL`; 16,384 is what the served files declare (`vision.longest_edge`) |
| `nemotron_h_omni` | min/max from `api.Options`, defaults 256 / 3328 | 256 … 3,328 with compat/002; exactly 256, flags inert, without it | `PROJECTOR_TYPE_NEMOTRON_V2_VL` as patched (ADR 0001) |
| `qwen4exp` | `--image-min-tokens 64 --image-max-tokens 4096` (fixed) | 64 … 4,096 | `PROJECTOR_TYPE_QWEN3VL`, `set_limit_image_tokens(8, 4096)` with the floor raised |
| `glmocr`, `muse-glimmer` | `--image-max-tokens 4096` (fixed) | the projector's own floor … 4,096 | `set_limit_image_tokens` in each projector |
| `gemma-embedding2` | `--image-min-tokens 280 --image-max-tokens 280` (fixed) | 280 | a Gemma 4 projector; upstream's rule |
| `mistral3`, `llama4`, `deepseekocr`, all others | none | projector default / structural | — |

**The fixed maximums date from the v0.40.25 fold.** Since b13494, llama.cpp caps an
image at a lower default (2,116 tokens for the Qwen family) unless
`--image-max-tokens` is passed, so the fork passes the ceiling each arch was served at
before. Older builds passed the Qwen family only the floor. See
[the fold record](../tasks/upstream-sync-0.40.25.md), "Image token caps".

**`qwen4exp`'s floor is the MLX runner's.** MLX scales an image up to 65,536 px (`visionMinPixels`),
which is 64 tokens at 32×32 px each. With the same floor, an image costs the same prompt tokens on
both runtimes. Measured on Metal, 2026-12-25, `qwen4:35b-a3b-q4_K_M`, think off, on the 377 OCRBench v1
images the floor reaches: 313 right at the projector's own 8 tokens, 330 at 64, and `nvfp4` on MLX 335.
The family's 1,024 has not been tried on `qwen4exp`.

`qwen35` and `qwen35moe` are in the Qwen row because `llama/compat`'s
`handle_qwen35_like_clip()` sets `clip.projector_type = "qwen3vl_merger"`, so they
load as `PROJECTOR_TYPE_QWEN3VL` — the branch that emits the "requires at minimum
1024 image tokens" warning.

**The row is a split inheritance, and measurements must say so.** Upstream
`ollama/ollama` owns the 1,024 floor and applies it to `qwen2vl`, `qwen25vl`,
`qwen3vl` and `qwen3vlmoe` with the value hardcoded. This fork owns the rest:
`87cf1100` extends the case to `qwen35`/`qwen35moe`, `cd98f642` names the constant
`qwenVLImageMinTokens`, and `handle_qwen35_like_clip()` — which is what makes the
extension follow — exists only here. **Qwen3.8 lands on the fork-added arm**: its
GGUF declares `model_family: "qwen35"`, as does qwen3.6. So a GGUF ladder measured
for either model is a **fork behaviour** and will not reproduce on stock ollama,
where the projector falls back to its own `set_limit_image_tokens(8, 4096)` — a
floor of 8, not 1,024. This is the GGUF side only; the MLX path never reaches
`visionServerArgs` and honours the model's own pixel window instead, which is why
one host yields two ladders for the same weights. Any expectations row taken for
this family records that in its provenance comment.

### 2.1 Gemma 4's vendor-documented budget ladder

Google's model card — **<https://ai.google.dev/gemma/docs/core/model_card_4>** —
specifies the supported visual token budgets as a **discrete ladder**, not a
continuous range:

> The supported token budgets are: **70, 140, 280, 560, and 1120.**

Consequences for this spec:

- **B6 — The shipped gemma4 defaults MUST be ladder values.** The fork ships
  **70 / 1120** ([ADR 0008](../adr/0008-gemma4-budget-fill-restores-1120.md)) —
  the documented floor and maximum. Moving a default to a non-rung requires
  superseding that ADR. Higher rungs preserve detail for OCR; lower rungs suit
  classification and video, and are selectable per request.
- **B7 — Delivered grids MUST be ladder-reachable.** The model only grounds
  `box_2d` accurately on grids satisfying `c·r ≤ B < (c+1)·(r+1)` for a supported
  budget B ([findings §9](../gemma4-bbox-investigation-findings.md)). The
  `llama/compat/004` budget-fill patch enforces this: the requested ceiling snaps
  down to the ladder (sub-70 clamps up), the image scales — up or down — to fill
  it, no letterbox. ADR 0007's interim 560 ceiling (a mitigation for the
  off-ladder defect, superseded by ADR 0008) applied only to unpatched payloads.
- **Off-ladder request values are accepted but snapped.** `gemma4ImageTokenBudget()`
  passes integers through; the payload snaps the ceiling (900 → 560) and ignores
  `min`. `MaxImageTokens`/`ImageTokensForSize` mirror the snap-and-fill so
  scheduling charges what llama-server delivers — including the upscale of small
  images to the budget (a 640×480 costs ~1064 tokens at ceiling 1120, not 132).

**Model sizes are not interchangeable for vision results.** Per the same card:

| variant | params | vision encoder | context |
|---|---|---|---|
| E2B | 2.3B effective (5.1B w/ embeddings) | ~150M | 128K |
| E4B | 4.5B effective (8B w/ embeddings) | ~150M | 128K |
| 12B Unified | 11.95B | **encoder-free** | 256K |
| 26B A4B (MoE) | 25.2B total / 3.8B active | ~550M | 256K |
| 31B Dense | 30.7B | ~550M | 256K |

The 12B is **encoder-free** while 26B/31B carry a ~550M vision encoder. These are
different vision paths, so a budget/bbox measurement taken on one size MUST NOT be
generalised to another without re-measuring — see
[vision-token-budget-measurements.md](../vision-token-budget-measurements.md) for the
per-size sweep and `run_budget_sweep.sh` for the harness.

## 3. Verifying that a flag binds

Adding an arch to the switch MUST be accompanied by an empirical check, because B4
cannot be established by reading the Go side.

**B8 — Image-token measurements MUST cancel the text prefix, and MUST NOT take it from
a text-only request.** Every probe in the procedure below MUST send one identical
prompt; a baseline measured with a different prompt puts the text-length difference
into every result. Beyond that, the prefix can tokenise *differently once an image is
attached*, so the text-only count is the wrong subtrahend even when the prompt matches:
measured 2026-08-08 on `nemotron_h_omni` (`nemotron3:33b-q8`, `0.32.5-dynres-4987dd49`),
`"Describe briefly."` costs 21 tokens text-only but 20 inside an image-bearing request,
while `gemma4:31b` costs 19 both ways. The offset is arch-specific and MUST be derived
per model, never assumed or carried over.

Procedure — the fingerprint method:

1. Calibrate the prefix from a two-image difference, which cancels it without assuming
   a grid: for one fixed prompt and two images A and B,
   `prefix = count(A) + count(B) − count(A, B)`, where `count` is `prompt_eval_count`
   at `num_predict: 1`. (Each of the three terms carries the prefix exactly once, twice
   summed minus once.) `vision-suite/measure.py` implements this.
2. Measure the same prompt with a **sub-budget** image (small enough that the
   proposed floor would bind, or large enough that a ceiling would). Image tokens are
   `prompt_eval_count − prefix`.
3. Repeat with the flag applied. The count MUST change in the predicted direction. If
   it does not, the projector is ignoring the flag and the arch MUST NOT be added
   (B4).
4. Re-measure at corpus-representative sizes to confirm the change is confined to the
   intended range.

Worked example (qwen3.6 `qwen35moe`, b9888 + 002, baseline 14). This one predates B8 but
survives it: its rows land on grid + 2 exactly (28×28 + 2 = 786, 49×49 + 2 = 2,403), which
is only possible if 14 was also the in-image prefix — so `qwen35moe`'s offset is 0, as
`gemma4`'s is. `nemotron_h_omni` remains the only arch measured with a non-zero offset.

That zero is no longer only an inference. Measured 2026-08-16 on the dense sibling
`qwen35` (`qwen3.8:27b-q4_K_M`, CUDA, `0.32.14-rc0-dynres-0-ga5d6590`) with the
two-image prefix method itself: prefix 13, text-only 13, so the offset is directly
**0** rather than deduced from grid arithmetic. The family's window measured
1,024 … 4,096 tokens exactly as §2 states — `image_min_pixels` 1,048,576 and
`image_max_pixels` 4,194,304 at stride 32, with only the min logged
`(custom value)` since `--image-max-tokens` was not passed to this family then (it is
since the v0.40.25 fold, so both bounds log as custom). Ladder
and provenance are in `[expect.cuda-dynres-903.qwen35]`.

| image | without floor | with `--image-min-tokens 1024` |
|---|---|---|
| 224×224 | 51 | 1026 |
| 448×448 | 198 | 1026 |
| 896×896 | 786 | 1026 |
| 1920×1080 | — | 2042 (floor does not bind) |
| 1568×1568 | — | 2403 (floor does not bind) |

## 4. Lineage rule

The maintained lineages pin different llama.cpp versions and patch them independently,
so the *consumers* of these flags can differ even though the Go-side switch is shared.
Consequences:

- Arch entries MAY be backported freely between lineages; **assertions about a
  projector's behaviour MAY NOT**. A change that adds an arch and also asserts what a
  *different* arch's projector does must be split, taking only the arch-specific half.
  (Concretely: `87cf1100` added the qwen floor *and* asserted `nemotron_h_omni` gets no
  flags. The first half was portable; the second described only `main`'s
  then-pristine `llama/` and was already false elsewhere.)
- Every lineage MUST keep `TestVisionServerArgs` expectations consistent with its own
  payload, and MUST re-check them whenever that payload changes. Expectations agreeing
  across lineages today is a coincidence of both carrying compat/002, not an invariant.

## 5. Conformance

- `TestVisionServerArgs` — the §2 table, per lineage per §4.
- `TestImageTokensForSize` — the replicated cost model for non-budgeted compat arches.
- The §3 fingerprint procedure, recorded in
  [vision-token-budget-measurements.md](../vision-token-budget-measurements.md) when
  an arch is added or a payload changes.
