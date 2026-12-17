#!/bin/bash
# main at 4d6951b7e (#534's and #536's merges: the scheduler counts each card's memory under the name llama-server
# gives it, and leaves out the tensors that stay on the CPU) as a Go-only swap onto v0.40.21-dynres, production's
# image, on the maintainer's word of 2026-12-16: "merged both, deploy them". Since the tag only docs/, README.md and
# Go source changed (checked below), so the native payload is the tag's and only /usr/bin/ollama differs. As
# swap-v0421.sh: refuse if any other file moved, build the publish-go target, copy the binary onto BASE, then check
# the stamp, the binary's sha and every payload file hash-identical to BASE. W is a clean worktree at MERGE.
# Host values (the buildx builder) come from a private env file kept on the host, not in this public fork;
# gate-host.env.example names them.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_BUILDER; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the deploy task directory}; W=${W:-$S/wt}; OUT=${OUT:-$S/gobin}
MERGE=4d6951b7e3590faad9c69acdac7680bd0d7093aa; TAGBASE=v0.40.21-dynres
BASE=maxusai/ollama:v0.40.21-dynres; BASE_STAMP=0.40.21-dynres-0-g3f465c2; TAG=${TAG:?TAG=the image to build, maxusai/ollama:main-STAMP}
die() { echo "### SWAP-MAIN536 FAILED $(date '+%F %T'): $*"; exit 1; }
echo "### SWAP-MAIN536 start $(date '+%F %T')"
docker image inspect "$BASE" >/dev/null 2>&1 || die "missing $BASE"
docker image inspect "$TAG" >/dev/null 2>&1 && die "$TAG already exists"
[ "$(git -C "$W" rev-parse HEAD)" = "$MERGE" ] || die "$W is not at $MERGE"
[ -z "$(git -C "$W" status --porcelain)" ] || die "$W is not clean"
moved=$(git -C "$W" diff --name-only "$TAGBASE" HEAD -- . ':!docs' ':!*.go' ':!README.md')
[ -z "$moved" ] || die "files outside docs/ other than README.md and Go source changed since $TAGBASE: $(echo $moved)"
gomoved=$(git -C "$W" diff --name-only "$TAGBASE" HEAD -- '*.go' | tr '\n' ' ')
echo "### only docs/, README.md and Go source changed since $TAGBASE; Go: ${gomoved:-none}"
bs=$(docker run --rm --entrypoint /bin/ollama "$BASE" --version 2>&1 | tail -1 | sed 's/.* //')
[ "$bs" = "$BASE_STAMP" ] || die "$BASE stamps $bs, not $BASE_STAMP"
cd "$W" || die "cd $W"
. scripts/env.sh >/dev/null
echo "### VERSION=$VERSION"
[ "$TAG" = "maxusai/ollama:main-$VERSION" ] || die "TAG=$TAG, but the worktree stamps $VERSION"
rm -rf "$OUT"; mkdir -p "$OUT"
CACHE=()
built=0
for try in 1 2 3; do
  docker buildx build --builder "$GATE_BUILDER" --platform=linux/amd64 ${OLLAMA_COMMON_BUILD_ARGS} --target publish-go \
    ${CACHE[@]+"${CACHE[@]}"} --output type=local,dest="$OUT" . > "$OUT.build-try$try.log" 2>&1 && { built=1; break; }
  echo "### publish-go try $try failed $(date '+%F %T') (see $OUT.build-try$try.log)"
done
[ $built = 1 ] || die "publish-go failed 3 times"
[ -x "$OUT/bin/ollama" ] || die "no binary"
printf 'FROM %s\nCOPY bin/ollama /usr/bin/ollama\nCOPY bin/ollama /bin/ollama\n' "$BASE" > "$OUT/Dockerfile.swap"
docker build -q -f "$OUT/Dockerfile.swap" -t "$TAG" "$OUT" >/dev/null || die "swap build failed"
want=$(sha256sum "$OUT/bin/ollama" | cut -c1-64)
for p in /usr/bin/ollama /bin/ollama; do
  got=$(docker run --rm --entrypoint sha256sum "$TAG" "$p" | cut -c1-64)
  [ "$got" = "$want" ] || die "$p sha $got != built $want"
done
stamp=$(docker run --rm --entrypoint /bin/ollama "$TAG" --version 2>&1 | tail -1 | sed 's/.* //')
[ "$stamp" = "$VERSION" ] || die "stamp $stamp != $VERSION"
hp() { docker run --rm --entrypoint sh "$1" -c 'cd /usr/lib/ollama && find . -type f -print0 | sort -z | xargs -0 sha256sum' ; }
hp "$BASE" > "$OUT/payload-base.sha"; hp "$TAG" > "$OUT/payload-swap.sha"
cmp -s "$OUT/payload-base.sha" "$OUT/payload-swap.sha" || die "payload differs from BASE"
echo "### payload: $(wc -l < "$OUT/payload-swap.sha") files hash-identical to $BASE"
echo "### llama-server: $(docker run --rm --entrypoint sh "$TAG" -c '/usr/lib/ollama/llama-server --version 2>&1 | grep -oE "commit [0-9a-f]+"')"
echo "### SWAP-MAIN536 DONE $(date '+%F %T'): $TAG stamps $stamp, binary $want, image $(docker image inspect "$TAG" --format '{{.Id}}' | cut -c8-19)"
