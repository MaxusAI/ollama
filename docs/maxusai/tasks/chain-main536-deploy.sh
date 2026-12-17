#!/bin/bash
# The maintainer's word of 2026-12-16: "merged both, deploy them" (#534 and #536, merged 2026-12-17 as 0a9910e41 and
# 4d6951b7e). Production goes from v0.40.21-dynres (0.40.21-dynres-0-g3f465c2) to main at 4d6951b7e, untagged:
#   1 swap-main536.sh: main's Go binary onto v0.40.21-dynres -> maxusai/ollama:main-STAMP, payload hash-identical;
#   2 deploy-main536.sh: mirror the live container, wait for an idle production, stop OLD (kept), start NEW, health
#     check, roll back on failure;
#   3 postdeploy-main536.sh: production's own preflight on both platforms against cuda-0-40-21 / mlx-cuda-0-40-21.
set -u
S=${S:?S=the deploy task directory}; W=${W:-$S/wt}; D=${D:-$S}
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
ts() { date '+%F %T'; }
VERSION=$(cd "$W" && . scripts/env.sh >/dev/null && echo "$VERSION")
[ -n "$VERSION" ] || { echo "### cannot read the worktree stamp"; exit 2; }
IMG=maxusai/ollama:main-$VERSION
EXP=${EXP:-$GATE_RUNS/expectations-main536-deploy.toml}
echo "### CHAIN-MAIN536 start $(ts): $(git -C "$W" rev-parse --short HEAD), stamp $VERSION, image $IMG"
cp "$W/docs/maxusai/vision-suite/preflight/expectations.toml" "$EXP" || exit 2
echo "### expectations for the post-deploy run: $EXP (from $(git -C "$W" rev-parse --short HEAD), sha256 $(sha256sum "$EXP" | cut -c1-12))"
S=$S W=$W TAG=$IMG bash "$D/swap-main536.sh"; rc=$?
[ $rc -eq 0 ] || { echo "### CHAIN-MAIN536 DONE (swap rc=$rc, nothing deployed) $(ts)"; exit 1; }
WANT=$(docker run --rm --entrypoint /bin/ollama "$IMG" --version 2>&1 | tail -1 | sed 's/.* //')
echo "### WANT=$WANT"
[ "$WANT" = "$VERSION" ] || { echo "### CHAIN-MAIN536 DONE ($IMG stamps $WANT, not $VERSION; nothing deployed) $(ts)"; exit 1; }
S=$S IMG=$IMG WANT=$WANT bash "$D/deploy-main536.sh"; rc=$?
echo "### deploy rc=$rc $(ts)"
[ $rc -eq 0 ] || { echo "### CHAIN-MAIN536 DONE (deploy rc=$rc) $(ts)"; exit $rc; }
S=$S EXP=$EXP T=$W IMG=$IMG WANT=$WANT bash "$D/postdeploy-main536.sh"; prc=$?
echo "### CHAIN-MAIN536 DONE deploy rc=0 postdeploy rc=$prc $(ts)"
exit $prc
