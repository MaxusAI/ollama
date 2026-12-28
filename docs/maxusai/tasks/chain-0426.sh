#!/bin/bash
# Every CUDA gate of the v0.40.26 fold after the build, in order. Nothing here merges, tags or deploys.
# usage: S=<run directory with a frozen worktree at S/wt and the build log at S/build-0426.log> LLAMA_SRC=<clone with b13665> EXTIMGS=<cached images> chain-0426.sh
set -u
S=${S:?}; LLAMA_SRC=${LLAMA_SRC:?}; EXTIMGS=${EXTIMGS:?}; T=$S/wt/docs/maxusai/tasks; export S EXTIMGS
ts() { date '+%F %T'; }
stop() { echo "### CHAIN-0426 STOPPED $(ts): $*"; exit 1; }
echo "### CHAIN-0426 start $(ts) drivers $(git -C "$S/wt" rev-parse --short HEAD)"
until grep -qE '^### BUILD-0426 (DONE|FAILED)' "$S/build-0426.log" 2>/dev/null; do sleep 60; done
WANT=$(sed -n 's/^### BUILD-0426 DONE .* stamps \([^,]*\),.*/\1/p' "$S/build-0426.log"); [ -n "$WANT" ] || stop "the build failed"
export WANT WANTF=$WANT; echo "### image stamps $WANT $(ts)"
# the guard-page gate: the 2080 Ti beside the MLX tests, then the big card
SM=75 GPU=1 WORK=$S/mmq-sm75 JOBS=6 bash "$T/mmq-0426-gate.sh" > "$S/gate903-sm75.log" 2>&1 & g75=$!
bash "$T/mlxtest-0426.sh" > "$S/mlxtest-0426.log" 2>&1; echo "### mlxtest rc=$? $(ts)"
for t in TestQuantizedMatmulNativeGlobalScale TestVisionGoldenParity TestVisionEndToEnd; do
  grep -q "^### $t: --- PASS: $t, 0 subtests skipped" "$S/mlxtest-0426.log" || stop "$t: $(grep "^### $t:" "$S/mlxtest-0426.log")"; done
wait $g75; echo "### guard gate sm_75 rc=$? $(ts)"
SM=120 GPU=0 WORK=$S/mmq-sm120 JOBS=8 bash "$T/mmq-0426-gate.sh" > "$S/gate903-sm120.log" 2>&1; echo "### guard gate sm_120 rc=$? $(ts)"
bash "$T/toolcalls-0426.sh" > "$S/toolcalls-0426.log" 2>&1; echo "### tool calls rc=$? $(ts)"
RUN=canary-g${WANT##*-g} bash "$T/canary-0426.sh" > "$S/canary-0426.log" 2>&1; echo "### canary rc=$? $(ts)"
grep -q '^### CANARY up' "$S/canary-0426.log" || stop "the canary never served"
bash "$T/gate6-0426.sh" > "$S/gate6-0426.log" 2>&1; echo "### gate6 rc=$? $(ts)"
bash "$T/jpeg-0426.sh" > "$S/jpeg-0426.log" 2>&1; echo "### jpeg rc=$? $(ts)"
echo "### CHAIN-0426 DONE $(ts)"
