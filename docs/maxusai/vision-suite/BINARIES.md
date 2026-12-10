# Benchmark binary archive

Every measurement in `docs/maxusai/` is attributable to one server binary, and
[ADR 0011](../adr/0011-preflight-expectations-are-versioned-code.md) keys
preflight expectations on the version string that binary reports. When the
payload moves, the old numbers do not become wrong — they become numbers about a
different build, and re-checking them needs the build back.

Binaries live on the benchmark host at `~/.ollama/binaries/`, **not in git** —
they are ~48 MB each. This file is the durable part: the identity and the recipe.
A host can be rebuilt from it; a binary sitting only in `/tmp` cannot.

## Archived

| version | git sha | payload | MLX | sha256 | notes |
|---|---|---|---|---|---|
| `0.32.5-maxusai-a5d65906` | [`a5d65906`](https://github.com/MaxusAI/ollama/commit/a5d65906) | llama.cpp **b10353** | pre-v0.32.14 pin | `d807360e94e0e17a…` | provenance for the 2026-08-16/17 vision work |
| `0.32.14-maxusai-9594f81e` | [`9594f81e`](https://github.com/MaxusAI/ollama/commit/9594f81e) | llama.cpp **b10434** | v0.32.14 pin | `711d4ad126773ddf…` | the `mlx-metal-0-32-14` preflight baseline |
| `0.32.14-maxusai-c82b0464` | [`c82b0464`](https://github.com/MaxusAI/ollama/commit/c82b0464) | llama.cpp **b10434** | v0.32.14 pin | `03f9f9289dbaba1b…` | last pre-0.33.0 deploy on :11435 (2026-08-22 → 27); preflight PASS 2026-08-22; rollback target (Go half) for the 0.33.0 swap |
| `0.33.0-maxusai-21cfe88e` | [`21cfe88e`](https://github.com/MaxusAI/ollama/commit/21cfe88e) | llama.cpp **b10488** | 27fec909 pin | `6ab35025981be587…` | provenance for the `mlx-metal-0-33-0` profile measurement and the 27fec909 golden recalibration; rollback target (Go half) for the 0.33.2 swap |
| `0.33.2-maxusai-2b95b4a5` | [`2b95b4a5`](https://github.com/MaxusAI/ollama/commit/2b95b4a5) | llama.cpp **b10630** | c793734e pin | `cd6033d6e72a430e…` | served :11435 2026-08-30 → 09-18; rollback target (BOTH halves archived); the v0.33.2 fold (#232, ADR 0033 xgrammar). Provenance for the `mlx-metal-0-33-2` profile measurement; preflight PASS 2026-08-30, goldens NOT recalibrated at this MLX pin. **Rolling back to it reinstates the pre-#3912 `fp_qmm_t` defect** on the gemma4 26b/31b vision `down_proj` (K = 4304): OCR-neutral on OCRBench, arithmetically wrong (ADR 0037) |
| `0.34.0-maxusai-8a7ba949` | [`8a7ba949`](https://github.com/MaxusAI/ollama/commit/8a7ba949) | llama.cpp **b10864** | d9add9d1 pin | `867ee5d6063d8f77…` | the v0.34.0 + v0.34.1 folds (#297, #302). The same build as `0.34.1-dynres-0-g8a7ba94` (ADR 0032, 2026-09-19 amendment): built 49 minutes before the fold tag, under the retired native stamp. Provenance for the `mlx-metal-0-34-0` profile (#306); preflight PASS 2026-09-18 (19/12); whitespace bound (#301) confirmed behaviourally on real documents across the MLX pin move. **rollback target** (both halves archived) — served `:11435` from 2026-09-18 13:17 to 2026-09-28 14:07, verified by version, a live MLX load reporting `0.32.2-61-gd9add9d`, and the dlopen path resolving the repo payload. Native gates pass: `mlxrunner` and all subpackages, and vision golden parity on 31b/26b/12b (max element delta 0.109 / 0.051 / 0.063) — the first build whose goldens were CHECKED at its MLX pin. **Promoted 2026-09-19** with the MLX #3912 kernel fix kept (ADR 0037): OCRBench v1, all 1000 items, `31b-nvfp4` 835/1000 against 0.33.2's 833/1000, exact McNemar p = 0.80 (`bench-runs/ocrbench-v1-1000-gemma4-31b-nvfp4-0340-vs-0332.json`) |
| `0.34.4-dynres-0-gb43ee8e` | [`b43ee8e3`](https://github.com/MaxusAI/ollama/commit/b43ee8e3) | llama.cpp **b11081** | 59d600b5 pin | `f343fea9ea7bc66e…` | the `v0.34.4-dynres` tag (#375), both halves built at the tag in a detached worktree. Not a profile's provenance: `mlx-metal-0-34-4` (#384) was measured on the fold's build, which has the same pins. Served `:11435` 2026-09-28 14:07 → 2026-10-01 23:45, and the rollback target for `0.35.0-dynres-0-g043f441`, which runs on this payload. Deployed with `OLLAMA_FORMAT_TWO_PASS=1` (ADR 0045) and `OLLAMA_KV_CACHE_TYPE=f16` (ADR 0043) added to the launchd environment, verified by version, the startup config, a live MLX load reporting `0.32.2-65-g59d600b`, and llama-server resolving the repo payload. Preflight PASS 23/12 on a `:11437` stage and again on production itself (`preflight/runs/preflight-mlx-metal-0344-prod-gb43ee8e.json`). Native gates pass: `go test ./mlxrunner/... -p 1 -count=1` with `OLLAMA_VISION_E2E=1`, 459 tests and 347 subtests passed, 0 failed, 1 skipped (`TestGlobalScaleSurvivesStorageBitExactly`), in the 18 of 24 packages that have tests; vision golden parity per model, each named by its manifest digest in the Apple Silicon host's store (ADR 0038): 31b-nvfp4 `637cc0ff1570` and 26b-nvfp4 `c8656f50f0a6`, both the 4-bit-tower artifacts, and 12b-nvfp4 `117d0d84cf2a`, at max sampled element delta 0.0898 / 0.0508 / 0.0625, and 26b-mlx-bf16 `fa29b1495bbb` at 0.0625. `go test ./mlx/... -p 1 -count=1`: 59 tests and 38 subtests passed, 0 failed, 1 skipped (`TestControlsDoNotStopWorker/replay_skip`), with `TestMulGatherQMMGlobalScale` passing on Metal (open item 4 of the [v0.34.4 fold record](../tasks/upstream-sync-0.34.4.md#open-items)). A think+format request on production drafts in pass one only, and its first GGUF load shows `--cache-type-k f16 --cache-type-v f16` and an f16 KV allocation. On 2026-09-29 the archived pairing, on a scratch server in production's environment, gave the fold's think-off answers byte for byte (189 of 189) and scored OCRBench v1 835/1000 against 0.34.0's 835/1000, exact McNemar p = 1.000 (`bench-runs/ocrbench-v1-1000-gemma4-31b-nvfp4-0344-vs-0340.json`). |
| `0.35.0-dynres-0-g043f441` | [`043f441a`](https://github.com/MaxusAI/ollama/commit/043f441a) | llama.cpp **b11081** | 59d600b5 pin | `7ea4fd966cc100f0…` | the `v0.35.0-dynres` tag (#427), a Go-only build at the tag in a detached worktree (`go build` with `build-macos.sh`'s flags and stamp). It runs on `0.34.4-dynres-0-gb43ee8e`'s payload, unchanged, so it has no payload archive of its own: the fold moves no native input. served `:11435` 2026-10-01 23:45 → 2026-10-11 09:29, binary only; the launchd plist is unchanged. Verified by version, the startup config, a live MLX load reporting `0.32.2-65-g59d600b` and a two-pass smoke. Preflight PASS 23/16 on a `:11437` stage and again on production itself (`preflight/runs/preflight-mlx-metal-0350-release-g043f441.json`, `-prod-g043f441.json`), resolved by `mlx-metal-0-34-4`, which now admits 0.35.0 (#437). Native gates pass: `go test ./mlxrunner/... -p 1 -count=1` with `OLLAMA_VISION_E2E=1`, 806 passed and 1 skipped. Rollback: the 0.34.4 binary; the payload is the same |
| `0.40.2-dynres-0-g5623192` | [`5623192c`](https://github.com/MaxusAI/ollama/commit/5623192c) | llama.cpp **b11351** (`631109b34`) | a59cc231 pin | `85597909da3be5ae…` | the `v0.40.2-dynres` tag (#460), both halves built at the tag in a detached worktree; payload archived as `payload-0.40.2-dynres-0-g5623192`. Served `:11435` 2026-10-11 09:29 → 2026-10-13 22:01. Preflight PASS 23/16 on `mlx-metal-0-40-2`, stage and production. **Rollback target** for `0.40.2-dynres.1-0-g3960244`: restore this binary and its payload, same plist |
| `0.40.2-dynres.1-0-g3960244` | [`39602449`](https://github.com/MaxusAI/ollama/commit/39602449) | llama.cpp **b11351** (`631109b34`) | a59cc231 pin | `023b4082a42240cf…` | the `v0.40.2-dynres.1` point tag, both halves built at the tag in a detached worktree; payload archived as `payload-0.40.2-dynres.1-0-g3960244`. Go-only on Metal: the tag's one native change (#462's 903) is `ggml-cuda/mmq.cu`; 14 of 19 libraries are byte-identical to 0.40.2's and 5 differ only by the build path in `__FILE__` strings. served `:11435` 2026-10-13 22:01 → 2026-10-14 10:13, deployed by a stopped swap of both halves; the launchd plist is unchanged. Native gate `go test ./mlx/... ./mlxrunner/... -p 1` with `OLLAMA_VISION_E2E=1`: 1296 passed, 0 failed, 8 skipped. Preflight PASS 23/16 on `mlx-metal-0-40-2`, stage and production (`preflight/runs/preflight-mlx-metal-0402-dynres1-release-g3960244.json`, `-prod-g3960244.json`), plus the deploy smoke (two-pass MLX and converted GGUF, GGUF vision, System One 400) |
| `0.40.2-dynres.1-17-g75c6d35` | [`75c6d350`](https://github.com/MaxusAI/ollama/commit/75c6d350) | llama.cpp **b11351** (`631109b34`) | a59cc231 pin | `70aa5739b89f1834…` | main at `75c6d350`: the v0.40.3 fold (#488) on the `v0.40.2-dynres.1` point tag plus #487, the same stamp as the CUDA host's production. A Go-only build at that commit in a detached worktree (`go build` with `build-macos.sh`'s flags and stamp), on `0.40.2-dynres.1-0-g3960244`'s payload, unchanged, so it has no payload archive of its own. Its Go is identical to #488's gated head `9f3baafce`. served `:11435` 2026-10-14 10:13 → 2026-11-08 11:16, binary only; the launchd plist is unchanged. Preflight PASS on a `:11437` stage and on production: `mlx-metal-0-40-2` 26/20 and `metal-0-40-2` 6/12 (`preflight/runs/preflight-{mlx-metal,metal}-0403-{release,prod}-g75c6d35.json`), plus the deploy smoke; no `local compat GGUF migration` line since the restart. Rollback: the `0.40.2-dynres.1-0-g3960244` binary; the payload is the same |
| `0.40.13-dynres-0-g85d6368` | [`85d63681`](https://github.com/MaxusAI/ollama/commit/85d63681) | llama.cpp **b11963** (`39febd2ad`) | 065ec468 pin (MLX-C 57731b00) | `6e8bf7b9ae1933b3…` | the `v0.40.13-dynres` tag (#501 on #498), both halves built at the tag in a detached worktree with `CLEAN_DEPS=1` (Metal toolchain re-downloaded after the Xcode 27.2 upgrade); payload archived as `payload-0.40.13-dynres-0-g85d6368`. Served `:11435` 2026-11-08 11:16 → 2026-11-15 06:05, by a stopped swap of both halves; the launchd plist unchanged. Native gate `go test ./mlx/... ./mlxrunner/... -p 1` with `OLLAMA_VISION_E2E=1`: 1659 passed, 0 failed, 10 skipped. Preflight PASS on the stage and on production: `mlx-metal-0-40-13` 26/20 and `metal-0-40-13` 10/22 (`preflight/runs/preflight-{mlx-metal,metal}-0413-{release,prod}-g85d6368.json`). The binary needs its own payload: it initialises MLX even for `--version`, so run beside the 0.40.2 payload it fails on MLX-C's new `mlx_get_array_buffer_size`. Rollback: the `0.40.2-dynres.1-17-g75c6d35` binary AND the `payload-0.40.2-dynres.1-0-g3960244` payload, together, with production stopped |
| `0.40.16-dynres-0-gd50a283` | [`d50a283a`](https://github.com/MaxusAI/ollama/commit/d50a283a) | llama.cpp **b12177** (`6c01da627`) | 54a70511 pin (MLX-C 57731b00) | `3041170d8276c48e…` | the `v0.40.16-dynres` tag (#508), both halves built at the tag in a detached worktree with `CLEAN_DEPS=1`; payload archived as `payload-0.40.16-dynres-0-gd50a283`. Served `:11435` 2026-11-15 06:05 → 2026-12-10 17:53, by a stopped swap of both halves; the launchd plist unchanged. #508's head (`0.40.13-dynres-11-gdbbdc0f`) was gated first (#512); the tag adds only #510 (qwen4_exp) and docs. Preflight PASS on the tag's stage and on production: `mlx-metal-0-40-16` 26/20 and `metal-0-40-16` 10/22 (`preflight/runs/preflight-{mlx-metal,metal}-0416-{release,prod}-gd50a283.json`); deploy smoke 4/4. Rollback: the `0.40.13-dynres-0-g85d6368` binary AND `payload-0.40.13-dynres-0-g85d6368`, together, with production stopped |
| `0.40.21-dynres-0-g3f465c2` | [`3f465c26`](https://github.com/MaxusAI/ollama/commit/3f465c26) | llama.cpp **b12973** (`59b716523`) | 6a4891e5 pin (MLX-C a26f2d58) | `cc441dffc00610e7…` | the `v0.40.21-dynres` tag (#523), both halves built at the tag in a detached worktree with `CLEAN_DEPS=1`; payload archived as `payload-0.40.21-dynres-0-g3f465c2`. **current** — deployed to `:11435` 2026-12-10 17:53 by a stopped swap of both halves; the launchd plist is unchanged. The fold's head (`0.40.19-dynres-7-g26a3229`) was gated first ([metal-leg-0.40.21.md](../tasks/metal-leg-0.40.21.md), #525, #530). Preflight PASS on the tag's stage and on production: `mlx-metal-0-40-21` 26/20 and `metal-0-40-21` 10/22 (`preflight/runs/preflight-{mlx-metal,metal}-0421-{release,prod}-g3f465c2.json`); deploy smoke 4/4 on the stage and 4/4 on production. Rollback: the `0.40.16-dynres-0-gd50a283` binary AND `payload-0.40.16-dynres-0-gd50a283`, together, with production stopped |

Full checksums:

```
d807360e94e0e17ac346df9bef198b6a182ef2f47bff78a0e772f6d1d67bad72  ~/.ollama/binaries/ollama-0.32.5-maxusai-a5d65906
711d4ad126773ddfadeac01c7fea1dc924c60bcfdaf071f9212909aa24ee7a61  ~/.ollama/binaries/ollama-0.32.14-maxusai-9594f81e
03f9f9289dbaba1bba2a5826a22e1aa85525e96c7e78942bf41828ff90908a71  ~/.ollama/binaries/ollama-0.32.14-maxusai-c82b0464
6ab35025981be587ff0a73f0b7ae007b608300defb46f176065c8f3f52d78139  ~/.ollama/binaries/ollama-0.33.0-maxusai-21cfe88e
cd6033d6e72a430e0b96170adb3d7408c908edfdae392654faeaae46f31e9ee2  ~/.ollama/binaries/ollama-0.33.2-maxusai-2b95b4a5
867ee5d6063d8f77be6d8278c51d18f49892f00aa80c38c51630227aa9f68a57  ~/.ollama/binaries/ollama-0.34.0-maxusai-8a7ba949
f343fea9ea7bc66e7c85fd47500fb2b6e5cc45aacc2f0dad49f7adac06940d83  ~/.ollama/binaries/ollama-0.34.4-dynres-0-gb43ee8e
7ea4fd966cc100f085e7c5d1e7e68096e538fb989af39e03a7e0204116eae249  ~/.ollama/binaries/ollama-0.35.0-dynres-0-g043f441
85597909da3be5ae8f3d4a203c80959bd9c1743ce834fa3c69b1de4f343ee434  ~/.ollama/binaries/ollama-0.40.2-dynres-0-g5623192
023b4082a42240cf237f5f77e078d3bad1f99b0c573592fe46915a875d446401  ~/.ollama/binaries/ollama-0.40.2-dynres.1-0-g3960244
70aa5739b89f1834ec0c77044cfe5b71f8719ca303e9a5a4a9d5bbabab337cc2  ~/.ollama/binaries/ollama-0.40.2-dynres.1-17-g75c6d35
6e8bf7b9ae1933b3209102934297beb2075907b35d1e63b473e886a1dadceb0e  ~/.ollama/binaries/ollama-0.40.13-dynres-0-g85d6368
3041170d8276c48e4b16f17411375e33554aef5b29f167519b3b564b9751c78b  ~/.ollama/binaries/ollama-0.40.16-dynres-0-gd50a283
cc441dffc00610e74f74a86bff553ddb3aee9a361f425ad546a496c2921fedcc  ~/.ollama/binaries/ollama-0.40.21-dynres-0-g3f465c2
```

## What b10353 is the provenance for

Everything measured 2026-08-16/17 and cited in these documents:

- [18-model campaign](../vision-campaign-2026-08-17-eighteen-model.md) — 36
  model-modes, both think modes
- [SPEC C1–C12](../spec/vision-bbox-response-contract.md) — every rate behind the
  bbox contract, including C2's 11-of-72 vs 0-of-36 and C7's 107-cell separation
- [low-temperature negative result](../vision-lowtemp-thinkon-negative-result.md)
- [seven-model campaign](../vision-campaign-2026-08-16-seven-model.md)

**None of those may be cited against b10434 without re-measurement.** The
preflight ladders reproduce exactly across the bump
([PR #166](https://github.com/MaxusAI/ollama/pull/166)), which is evidence the
payload move is inert for *token accounting* — it says nothing about generative
quality, which is what those documents measure.

## A binary is not a rollback on its own

**The archived binary does not carry its MLX payload.** The MLX library is
`dlopen`'d at runtime by `libOllamaRoots()` (`mlx/dynamic.go`), whose
search path falls back to the repo's `build/lib/ollama` — and the launchd server
resolves it the same way, because the repo root has no sibling `lib/ollama`.

Measured 2026-08-30: `ollama-0.33.0-maxusai-21cfe88e`, started after the repo had
been rebuilt at MLX `c793734`, reported `MLX version=0.32.1-37-gc793734` — old
Go, new MLX, a pairing nothing was ever measured on. `mlx_payload_pin` failed it
against the profile's `27fec909`, which is what that check is for.

So "rollback target" meant **the Go half** only, and for the rows above
`0.33.2` it still does: a true rollback to those needs a checkout and rebuild
(`CLEAN_DEPS=1`, below) so `build/lib/ollama` holds that pin's MLX again.

**From 2026-09-18 the payload is archived too.** `~/.ollama/binaries/` now holds
`payload-0.33.2-maxusai-2b95b4a5/`, `payload-0.34.0-maxusai-8a7ba949/` and
`payload-0.34.4-dynres-0-gb43ee8e/` beside the binaries, so rolling between those is a copy rather than a ~25 minute cold
rebuild — which on this host also depends on Xcode's separately-downloadable Metal
toolchain being installed. Archiving only the binary made every earlier row a
one-way door in practice; see "Adding one".

Either way, verify what you actually got by reading the engine-init line before
trusting a restored server.

## Rebuilding one

`build-macos.sh` derives the stamp, so a rebuild is a checkout away:

```sh
git checkout a5d65906
CLEAN_DEPS=1 OUT=/tmp/ollama-rebuild sh docs/maxusai/vision-suite/build-macos.sh
```

`CLEAN_DEPS=1` matters when moving between payload pins: the compat patches are
applied to the vendored llama.cpp checkout as working-tree edits, and CMake's
stash/fetch/unstash cycle fails across a version change.

**Do not expect a byte-identical binary.** `-trimpath` removes absolute paths,
but Go and the native payload are not reproducible builds here. The checksums
above identify the archived artefacts; they are not a target a rebuild must hit.
The version string is the identity that matters, because it is what preflight
gates on.

## Adding one

Archive **both halves** whenever a payload pin moves, before the new build
replaces them on the host. The binary alone is not enough — it does not carry
its MLX (above), so a binary-only archive cannot restore a working pairing:

```sh
VER=$(OLLAMA_HOST=127.0.0.1:1 /tmp/ollama-vs --version 2>&1 \
  | sed -n 's/^Warning: client version is //p')
cp -p /tmp/ollama-vs ~/.ollama/binaries/ollama-$VER
mkdir -p ~/.ollama/binaries/payload-$VER
cp -R build/lib/ollama/. ~/.ollama/binaries/payload-$VER/
```

Archive the OUTGOING pairing the same way before overwriting it, because
`build/lib/ollama` is the only copy of the payload the running server resolves.

Then add a row here with its sha256 and what it is the provenance for.
