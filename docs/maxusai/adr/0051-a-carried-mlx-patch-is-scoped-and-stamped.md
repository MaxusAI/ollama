# ADR 0051: A carried MLX patch is scoped to its platform and named in the MLX stamp

- **Status:** proposed (2026-12-06). The maintainer asked for the first carry: "carry the patch in
  the fork as an MLX compat patch". The scoping and stamp rules below are this ADR's proposal.
- **Date:** 2026-12-06
- **Deciders:** the maintainer
- **Upstream:** not filed. The ml-explore/mlx pull request is drafted and held until the
  motivating report (ollama issue 20175) is reproduced on this fork's hardware.

## Context

**What fails.** Since ml-explore/mlx#3523, a Metal command buffer that fails records the error in
its own completion handler, and poisons only the events *that buffer* signals. A synchronous
eval whose tape crosses the per-buffer op limit on its last op (50 on M-series Max) commits every
kernel in one buffer and its completion signal alone in the next, empty one. Measured on an
M5 Max, macOS 26.7.3, MLX `6a4891e5`, with the 51-op read-back of Qwen4's per-layer-embedding
row IDs (`mlxrunner/model/qwen4_exp/ple_host.go`):

| What | Result |
|---|---|
| Command buffers per eval | 201 of 202: 51 dispatches with no signal, then 0 dispatches with 1 signal |
| Signalling buffer's completion handler, after the CPU wakes | 166–333 µs later (median 206 µs), 202 of 202 |

So the CPU wakes on the later signal, runs `Event::wait()`'s post-wait `check_error()` before any
handler has run, and reads memory the GPU never wrote. The existing guard,
`CommandEncoder::get_command_encoder()` refusing new work once the error is set, misses it twice:
the failed buffer's handler has not run yet, and a signal-only buffer opens no encoder.

**The fix, under an emulated failure.** MLX has no way to fail a command buffer on demand, so an
interposer outside the tree never submitted the 51-dispatch buffer and ran its handlers with
`MTLCommandBufferStatusError`, as Metal does. Six read-back rounds, the buffer failed in round 3:

| MLX | Rounds 0–5 |
|---|---|
| control (`6a4891e5`, same build options) | ok ok ok **STALE** ERROR ok |
| patched | ok ok ok **ERROR** ok ok |

Control returned stale IDs with no error and raised one round late, against an unrelated eval.
The same harness filled the allocator cache with float32 −1.0644 first. The stale IDs were
zeros, inside `ple_host.go`'s range check, so the failure can be silently wrong output as well as
a panic. Ollama's MLX Go suite gives identical results on both (2,571 passed, the same 11
failing), and the read-back's p50 moved +5 µs on average over six paired 1,000-round runs, against
±40 µs run-to-run noise.

**Why carry it.** Until upstream raises this itself, a GPU failure under memory pressure, or a GPU
fault in another process, comes back to the runner as success.

**Why carrying needs rules.** `cmake/apply-git-patches.cmake` already applies `mlx/compat/mlx/*.patch`
to the MLX source on every platform (upstream carried a patch there in October 2026), but two
things break for this fork:

- **Scope.** The CUDA image builds MLX from the same `mlx/` directory. A Metal-only patch would
  change its source tree for code it never compiles.
- **Identity.** `mlx/CMakeLists.txt` stamps libmlx with `git describe --dirty`, so any carried
  patch stamps `-dirty`, and preflight's `mlx_payload_pin` fails every `-dirty` payload, because it
  cannot tell a carried patch from a local edit. The library-read fallback dropped the suffix
  instead, so it read a `-dirty` library as the bare pin and passed it.

## Decision

1. **Carry the fix** as `mlx/compat/mlx-metal/0001-metal-cpu-wait-checks-command-buffers.patch`.
   It is made against `6a4891e5` (the v0.40.21 pin) and applies to `fc344c98` (main's pin at the
   time) with line offsets only.
2. **`mlx/compat/mlx-metal/` applies on Apple builds only.** `mlx/compat/mlx/` stays upstream's
   every-platform directory. `cmake/mlx-carry.cmake` holds the list, and both the patch step
   (`cmake/local.cmake`) and the stamp (`mlx/CMakeLists.txt`) read it, so they cannot disagree.
3. **The stamp names the carried set.** When the MLX tree is the pinned commit plus exactly the
   carried patches, `-dirty` becomes `-carry.<id>`, e.g. `0.32.5-48-g6a4891e-carry.da003eda`. The
   comparison is made against HEAD plus the patches in a scratch index. The id is the first 8 hex
   of a SHA-256 over the patch files' SHA-256s, in apply order. Any other edit keeps `-dirty`. The
   id names the patch set and `-g<sha>` names the pin, so one patch carried on two pins keeps its id.
4. **A profile pins the set it was measured with** as `mlx_carry = "<id>"` beside `mlx_build`.
   `mlx_payload_pin` fails in both directions: a payload carrying a set the profile does not name,
   and a profile naming a set the payload does not carry. The library-read fallback keeps the
   suffix.
5. **Drop the patch when upstream MLX raises the failure itself** and the pin moves past it. The
   stamp then returns to a bare `-g<sha>`, and profiles drop `mlx_carry`.

## Consequences

- **A Metal profile for a build that carries this patch pins `mlx_carry = "da003eda"`** and is
  measured on that build, not copied from one without it. The v0.40.21 build being deployed now does
  not carry it, so its profile keeps no `mlx_carry`.
- **CUDA and ROCm payloads, and their stamps, do not change.**
- **An upstream sync that moves `MLX_VERSION` must still apply the patch.** If it does not, the
  applier stops the build. Regenerating the patch changes the id, and with it every profile's pin,
  which is intended: the payload changed.
- **The stamp follows the tree in an existing build directory.** The patch step re-runs on every
  build, after ExternalProject's git update step. The MLX configure, which computes the stamp,
  re-runs when a carried patch is added, removed or edited, when a file a patch touches changes,
  or when the checkout's HEAD moves (`ollama_mlx_carry_watch`). Without that watch, a build that
  last configured on a clean tree applied a re-added patch, compiled it, and still stamped the
  bare pin (measured 2026-12-06). With it, each step stamped what the tree held, and a no-op
  build did not re-configure.
- **Not covered:**
  - CUDA, and GPU-side waits (`Event::wait(Stream)`, fences);
  - what failed on the reporter's machine. The patch makes the read that depends on a failed
    buffer throw, instead of returning stale memory.

## Amendment 2026-12-20: the patch regenerated for MLX 30cf178b (the v0.40.25 fold)

The v0.40.25 fold moves `MLX_VERSION` from `6a4891e5` to `30cf178b`, and the patch as first cut fails there,
in `mlx/backend/metal/device.cpp`. As decided above, the applier stopped the build rather than carry a
partial patch. Between the two pins, MLX reworked the paths the patch edits to recover from allocation
failures:
- `signal_event` moves the event into `signal_events_` before encoding;
- `commit()` keeps its completion handler's state in a shared `Done` and makes the next buffer before
  committing.

The regenerated patch:
- records the signal before the event moves;
- keeps the `handled` flag in `Done`;
- records the buffer before attaching its handler, so a failed allocation leaves nothing to undo.

Its diff is exactly MLX commit `eead09184` on `30cf178b`.

- **The id moves `da003eda` → `2f2e2132`.** The fold's carried build stamps libmlx
  `0.32.5-108-g30cf178-carry.2f2e2132` (`0.40.21-dynres-18-g4c27407`, M5 Max, macOS 26.7.3). Its first
  Metal profile pins `mlx_carry = "2f2e2132"`, measured on that build. The Consequences above name
  `da003eda`, which no build carries any more.
- **It does what the first cut did, on the fork's own payloads.** `failtest.cpp` replays the PLE
  read-back: 51 scalar adds in one command buffer, with the eval's signal alone in the next. It was
  linked to the fold's payload with and without the carry:

  | case | without the carry | with the carry |
  |---|---|---|
  | no injected failure | ok × 6 | ok × 6 |
  | 4th buffer fails (51 dispatches, no signal) | ok ok ok **STALE** ERROR ok | ok ok ok **ERROR** ok ok |
  | 4th buffer fails while holding the signal (20 dispatches) | ok ok ok ERROR ok ok | ok ok ok ERROR ok ok |

  MLX's own `tests/alloc_failure_tests.cpp` passes on the regenerated patch: 9 of 9 test cases,
  824 assertions, against 803 unpatched. The 21 extra assertions are the patch's own allocation points
  (measured 2026-12-15 on the MLX branch).
- **Still needed.** At `30cf178b`, upstream still reports a failed command buffer only from its
  completion handler, so a CPU wait can still wake before that handler runs.
- **Upstream ollama v0.40.23 removed the GPU read-back that motivated this ADR.** Qwen4's
  host-backed PLE row IDs are now hashed on the host, and an out-of-range ID returns an error rather
  than panicking. Other CPU reads of MLX arrays remain, such as token history and input IDs, and they
  can still hit the defect this patch covers.
