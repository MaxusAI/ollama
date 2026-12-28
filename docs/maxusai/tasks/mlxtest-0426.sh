#!/bin/bash
# The MLX Go tests of the v0.40.26 fold (as mlxtest-0425.sh; the MLX pin does not move) against the fold image's own CUDA payload, on GPU0, outside the image. In the
# plain golang container they skip (no libmlx), so this is the only run that executes the MLX runner port before the
# canary: the scheduler's panic recovery, stop sequences and intermediate metrics, the stored global scales where MLX
# now applies them itself (ADR 0039: QuantizedMatmul's native path, qwen4's staged PLE rows), the gemma4
# batch-row test, the vision e2e smoke and goldens. Method as in the v0.34 fold's golden312.sh (lost with its scratch
# directory): the payload's mlx_cuda_v13 symlinked at build/lib/ollama, its include dir beside it (MLX finds CCCL
# relative to the library's parent, not CUDA_PATH), one PTX cache dir per MLX pin, the store read-only.
# A skipped Go test prints ok, so the summary counts SKIP lines and names them, and the run fails (rc 4) when MLX did not
# load or a ported test did not PASS: the first run on 2026-12-02 printed ok for 39 packages with 1041 skips, because
# libmlx.so resolves cuBLAS, NVRTC and nvJitLink through its RPATH $ORIGIN/../cuda_v13 and only mlx_cuda_v13 had been
# extracted. The payload now carries both directories, side by side as in the image.
# /tmp is a directory on the task's disk: upstream's KV disk-cache tests (v0.40.22) write under t.TempDir() and refuse a
# disk without their free-space reserve, which the container's own /tmp on this host's root disk is. That run read about
# 36 such refusals as failures (2026-12-20).
# GOTOOLCHAIN=auto: go.mod asks for go 1.26.12 since this fold and the golang:1.26 image is 1.26.11, which refuses with
# GOTOOLCHAIN=local and runs no test at all (2026-12-20, rc 1 in three seconds). The toolchain comes from GOMODCACHE.
set -u
# Host values (results directory, model-store volume, production's port and container, the gate GPU and CPUs) come from
# a private env file kept on the host, not in this public fork; gate-host.env.example names them.
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_RUNS GATE_STORE_VOLUME GATE_GPU; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory, holding the worktree at \$S/wt}; W=$S/wt
IMG=${IMG:-maxusai/ollama:sync-0.40.26-fold}
PAY=$S/payload-0426; STORE=$(docker volume inspect "$GATE_STORE_VOLUME" --format '{{.Options.device}}')/models
LOG=${LOG:-$S/mlxtest-0426.go.log}
ts() { date '+%F %T'; }
echo "### MLXTEST-0426 start $(ts) head $(git -C $W rev-parse --short HEAD)"
until docker image inspect "$IMG" >/dev/null 2>&1 || grep -q 'BUILD-0426 FAILED' $S/build-0426.log 2>/dev/null; do sleep 300; done
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "### no image"; exit 2; }
rm -rf "$PAY" "$S/mlxtest-tmp"; mkdir -p "$PAY" "$S/jitcache" "$S/gocache" "$S/gomodcache" "$S/mlxtest-tmp"
cid=$(docker create "$IMG"); docker cp "$cid:/usr/lib/ollama/mlx_cuda_v13" "$PAY/" >/dev/null
docker cp "$cid:/usr/lib/ollama/cuda_v13" "$PAY/" >/dev/null; docker rm "$cid" >/dev/null
[ -d "$PAY/mlx_cuda_v13/include" ] || { echo "### payload has no include dir"; exit 2; }
[ -e "$PAY/cuda_v13/libcublas.so.13" ] || { echo "### payload has no cuda_v13"; exit 2; }
echo "### payload: $(ls $PAY/mlx_cuda_v13 | wc -l) entries, libmlx $(ls $PAY/mlx_cuda_v13 | grep -c '^libmlx')"
mkdir -p "$W/build/lib/ollama"
ln -sfn /payload/mlx_cuda_v13 "$W/build/lib/ollama/mlx_cuda_v13"
ln -sfn /payload/mlx_cuda_v13/include "$W/build/lib/ollama/include"
ln -sfn /payload/cuda_v13 "$W/build/lib/ollama/cuda_v13"
GPU_FIT=${GPU_FIT:-$GATE_RUNS/tools/gpu-fit.sh}; . "$GPU_FIT" || { echo "### no GPU-fit helper at $GPU_FIT"; exit 2; }
wait_fit "$(need_for gemma4:31b-nvfp4)" "MLX tests"
echo "### GPU$GATE_GPU free $(nvidia-smi -i $GATE_GPU --query-gpu=memory.free --format=csv,noheader) $(ts)"
docker run --rm --name mlxtest-0426 --gpus "\"device=$GATE_GPU\"" -u 1000:1000 \
  -v "$W:/src:ro" -v "$PAY:/payload:ro" -v "$STORE:/models:ro" -v "$S/jitcache:/jit" -v "$S/mlxtest-tmp:/tmp" \
  -v "$S/gocache:/gocache" -v "$S/gomodcache:/gomodcache" -w /src \
  -e GOCACHE=/gocache -e GOMODCACHE=/gomodcache -e HOME=/tmp -e GOFLAGS=-buildvcs=false -e GOTOOLCHAIN=auto \
  -e LD_LIBRARY_PATH=/payload/mlx_cuda_v13:/payload/cuda_v13 -e CUDA_PATH=/payload/mlx_cuda_v13 -e CUDA_HOME=/payload/mlx_cuda_v13 \
  -e MLX_PTX_CACHE_DIR=/jit/mlx-ptx-sm120-30cf178b-test -e OLLAMA_MODELS=/models -e OLLAMA_VISION_E2E=1 \
  golang:1.26 sh -c 'if ldd /src/build/lib/ollama/mlx_cuda_v13/libmlx.so | grep "not found"; then echo "### libmlx.so has unresolved dependencies"; exit 3; fi
    go test -count=1 -timeout 60m -v ./mlx/... ./mlxrunner/... 2>&1' > "$LOG" 2>&1
rc=$?
# Packages end in "ok  <TAB>pkg" or "FAIL<TAB>pkg"; a bare "FAIL" line precedes each failing package and ends the run, so
# '^FAIL' alone counts a failing package twice plus one (the v0.40.21 run read 13 for 6). Top-level tests start the line;
# subtests are indented.
echo "### go test rc=$rc $(ts): packages ok $(grep -cE '^ok[[:space:]]' $LOG), FAIL $(grep -cE '^FAIL[[:space:]]' $LOG); top-level tests PASS $(grep -c -- '^--- PASS' $LOG), FAIL $(grep -c -- '^--- FAIL' $LOG); all FAIL lines $(grep -c -- '--- FAIL' $LOG), SKIP $(grep -c -- '--- SKIP' $LOG)"
grep -- '--- FAIL' "$LOG" | head -20
noload=$(grep -c 'failed to load MLX dynamic library' "$LOG")
echo "### MLX load failures: $noload"
for t in TestSchedulerRecoversPanic TestSchedulerRecoversNonMemoryPanic TestSchedulerCancellationIsNotFatal \
         TestReportFatalDeliversToAdmittedCallers TestSchedulerReportsFirstPanicThroughGuard \
         TestSchedulerReportsFirstPanicThroughMLXThread TestGenerationOutputStopAndMetrics TestSharedPrefixMediaIdentity \
         TestQuantizedMatmulNativeGlobalScale TestPleStageDedupHitsAndValues TestVisionEndToEnd TestVisionGoldenParity; do
  # a parent whose subtests all skip still prints PASS, so its skipped subtests count against it
  r=$(grep -m1 -E -- "^--- [A-Z]+: $t " "$LOG" | sed 's/ (.*//'); sk=$(grep -cE -- "--- SKIP: $t/" "$LOG")
  echo "### $t: ${r:-not run}, $sk subtests skipped"
  case "$r" in "--- PASS: $t") [ "$sk" = 0 ] || noload=$((noload+1));; *) noload=$((noload+1));; esac
done
[ $rc = 0 ] && [ "$noload" -gt 0 ] && { echo "### VACUOUS: MLX did not load or a ported test did not pass"; rc=4; }
echo "### skipped (first 30):"; grep -- '--- SKIP' "$LOG" | sed 's/ (.*//' | head -30
echo "### leftover: $(docker ps -q --filter name=mlxtest-0426 | wc -l) containers, GPU$GATE_GPU $(nvidia-smi -i $GATE_GPU --query-gpu=memory.used --format=csv,noheader)"
echo "### MLXTEST-0426 DONE rc=$rc $(ts)"
exit $rc
