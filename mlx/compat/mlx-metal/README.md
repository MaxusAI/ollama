# mlx/compat/mlx-metal — Metal-only MLX patches the fork carries

The build applies these patches to the MLX source **on Apple builds only**, after `mlx/compat/mlx/`
(which applies everywhere). They touch `mlx/backend/metal`, which no other platform compiles, so
the CUDA payload and its MLX stamp stay as they are. The rules are in
[ADR 0051](../../../docs/maxusai/adr/0051-a-carried-mlx-patch-is-scoped-and-stamped.md), and
the list of directories is in `cmake/mlx-carry.cmake`.

| Patch | What it does | Drop when |
|---|---|---|
| `0001-metal-cpu-wait-checks-command-buffers.patch` | A CPU wait on a GPU-signalled event raises a failed command buffer that the signal depends on, instead of returning memory the GPU never wrote | upstream MLX raises it itself |

**The stamp names the set.** A tree that is the pinned commit plus exactly these patches stamps
libmlx `-carry.<id>` instead of `-dirty`, for example `0.32.5-108-g30cf178-carry.2f2e2132`. A
preflight profile measured on that build records the id as `mlx_carry`. Adding, editing or
removing a patch changes the id, and the profile must be re-measured.

**Adding or regenerating a patch.**

1. Make it in an MLX checkout at the pin in `MLX_VERSION`, with `git diff` and paths relative
   to the MLX root.
2. Give it the next number. The applier runs patches in file-name order.
3. Rebuild. The patch step runs on every build, and the MLX configure re-stamps when a patch
   or a file it touches changes. A source tree that holds an older version of an edited patch
   stops the build, because the new patch neither applies nor reverses. Remove
   `build/_deps/mlx-src` in that case.
