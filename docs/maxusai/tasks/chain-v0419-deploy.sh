#!/bin/bash
# The maintainer's word of 2026-12-03: "deploy v0.40.19-dynres to the CUDA host". Production goes from
# v0.40.13-dynres (0.40.13-dynres-0-g85d6368) to the tag v0.40.19-dynres (c59b25413, #517's merge):
#   1 swap-v0419.sh (run first, on its own): the tag's Go binary onto sync-0.40.19-fold, the image that passed gates
#     3-6 on CUDA -> maxusai/ollama:v0.40.19-dynres, payload hash-identical. This chain waits for its DONE line.
#   2 deploy-v0419.sh: mirror the live container, wait for an idle production, stop OLD (kept), start NEW, health
#     check, roll back on failure.
#   3 postdeploy-v0419.sh: production's own preflight on both platforms against the cuda-0-40-19 profiles.
set -u
S=${S:?S=the fold task directory}; W=${W:-$S/wt}; D=$W/docs/maxusai/tasks
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
EXP=${EXP:-$GATE_RUNS/expectations-v0419-deploy.toml}
ts() { date '+%F %T'; }
echo "### CHAIN-V0419 start $(ts)"
cp "$W/docs/maxusai/vision-suite/preflight/expectations.toml" "$EXP" || exit 2
echo "### expectations for the post-deploy run: $EXP (from $(git -C "$W" rev-parse --abbrev-ref HEAD) $(git -C "$W" rev-parse --short HEAD), sha256 $(sha256sum "$EXP" | cut -c1-12))"
until grep -qE '^### SWAP-V0419 (DONE|FAILED)' "$S/swap-v0419.log" 2>/dev/null; do sleep 60; done
grep -q '^### SWAP-V0419 DONE' "$S/swap-v0419.log" || { echo "### swap failed: $(grep '^### SWAP-V0419 FAILED' "$S/swap-v0419.log")"; echo "### CHAIN-V0419 DONE (swap failed, nothing deployed) $(ts)"; exit 1; }
echo "### swap $(grep '^### SWAP-V0419 DONE' "$S/swap-v0419.log")"
S=$S bash "$D/deploy-v0419.sh"; rc=$?
echo "### deploy rc=$rc $(ts)"
[ $rc -eq 0 ] || { echo "### CHAIN-V0419 DONE (deploy rc=$rc) $(ts)"; exit $rc; }
S=$S EXP=$EXP bash "$D/postdeploy-v0419.sh"; prc=$?
echo "### CHAIN-V0419 DONE deploy rc=0 postdeploy rc=$prc $(ts)"
exit $prc
