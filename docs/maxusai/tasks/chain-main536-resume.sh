#!/bin/bash
# Resume of chain-main536-deploy.sh after its first deploy attempt rolled back (2026-12-17 11:19:51) on an env-order
# difference between OLD and NEW, which deploy-main536.sh now compares as a set. The swap is not repeated: IMG was
# built and checked by swap-main536.sh at 11:19:35 (payload 5316 files hash-identical to v0.40.21-dynres); this
# re-reads its stamp, then runs deploy and postdeploy as the chain does.
set -u
S=${S:?S=the deploy task directory}; W=${W:-$S/wt}; D=${D:-$S}
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
ts() { date '+%F %T'; }
VERSION=$(cd "$W" && . scripts/env.sh >/dev/null && echo "$VERSION")
IMG=maxusai/ollama:main-$VERSION; EXP=${EXP:-$GATE_RUNS/expectations-main536-deploy.toml}
WANT=$(docker run --rm --entrypoint /bin/ollama "$IMG" --version 2>&1 | tail -1 | sed 's/.* //')
echo "### CHAIN-MAIN536-RESUME start $(ts): $IMG stamps $WANT; expectations $EXP sha256 $(sha256sum "$EXP" | cut -c1-12)"
[ -n "$VERSION" ] && [ "$WANT" = "$VERSION" ] || { echo "### $IMG stamps '$WANT', not '$VERSION'; nothing deployed"; exit 1; }
S=$S IMG=$IMG WANT=$WANT bash "$D/deploy-main536.sh"; rc=$?
echo "### deploy rc=$rc $(ts)"
[ $rc -eq 0 ] || { echo "### CHAIN-MAIN536-RESUME DONE (deploy rc=$rc) $(ts)"; exit $rc; }
S=$S EXP=$EXP T=$W IMG=$IMG WANT=$WANT bash "$D/postdeploy-main536.sh"; prc=$?
echo "### CHAIN-MAIN536-RESUME DONE deploy rc=0 postdeploy rc=$prc $(ts)"
exit $prc
