#!/bin/bash
# The maintainer's word of 2026-12-10: "go ahead", confirmed as deploy after the merges. Production goes from
# v0.40.19-dynres (0.40.19-dynres-0-gc59b254) to the tag v0.40.21-dynres (#523's merge):
#   1 swap-v0421.sh: the tag's Go binary onto sync-0.40.21-fold, the image that passed gates 3-6 on CUDA
#     -> maxusai/ollama:v0.40.21-dynres, payload hash-identical;
#   2 deploy-v0421.sh: mirror the live container, wait for an idle production, stop OLD (kept), start NEW, health
#     check, roll back on failure;
#   3 postdeploy-v0421.sh: production's own preflight on both platforms against the tag's cuda-0-40-21 profiles.
set -u
S=${S:?S=the fold task directory}; W=${W:-$S/wt-tag}; D=${D:-$W/docs/maxusai/tasks}
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
EXP=${EXP:-$GATE_RUNS/expectations-v0421-deploy.toml}
ts() { date '+%F %T'; }
echo "### CHAIN-V0421 start $(ts): tag $(git -C "$W" describe --exact-match HEAD 2>/dev/null) at $(git -C "$W" rev-parse --short HEAD)"
cp "$W/docs/maxusai/vision-suite/preflight/expectations.toml" "$EXP" || exit 2
echo "### expectations for the post-deploy run: $EXP (from $(git -C "$W" rev-parse --short HEAD), sha256 $(sha256sum "$EXP" | cut -c1-12))"
S=$S W=$W bash "$D/swap-v0421.sh"; rc=$?
[ $rc -eq 0 ] || { echo "### CHAIN-V0421 DONE (swap rc=$rc, nothing deployed) $(ts)"; exit 1; }
WANT=$(docker run --rm --entrypoint /bin/ollama maxusai/ollama:v0.40.21-dynres --version 2>&1 | tail -1 | sed 's/.* //')
echo "### WANT=$WANT"
S=$S WANT=$WANT bash "$D/deploy-v0421.sh"; rc=$?
echo "### deploy rc=$rc $(ts)"
[ $rc -eq 0 ] || { echo "### CHAIN-V0421 DONE (deploy rc=$rc) $(ts)"; exit $rc; }
S=$S EXP=$EXP T=$W WANT=$WANT bash "$D/postdeploy-v0421.sh"; prc=$?
echo "### CHAIN-V0421 DONE deploy rc=0 postdeploy rc=$prc $(ts)"
exit $prc
