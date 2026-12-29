#!/bin/bash
# Tag v0.40.26-dynres (#549's merge) as a Go-only swap onto sync-0.40.26-fold, the image that passed gates 3-6 on
# CUDA. Only on the maintainer's word. As swap-v0425.sh: refuse if any other file moved, build the publish-go target,
# copy the binary onto BASE, then check the stamp, the binary's sha and every payload file hash-identical to BASE.
# What may have moved since adcec0472, the image's build commit: docs/, Go source and the README. No build file is
# allowed this time (swap-v0425.sh had three reviewed ones); any other file stops the swap.
# The payload hash check cannot stand in for this guard: the payload is BASE's own, so it matches whatever the tag's
# build files say. The guard is what ties the tag's sources to the gated payload.
# Host values (the buildx builder) come from a private env file kept on the host, not in this public fork;
# gate-host.env.example names them. W is a clean worktree at the tag. TAG can be overridden for a rehearsal.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_BUILDER; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory}; W=${W:-$S/wt-tag}; OUT=${OUT:-$S/gobin-v0426}
TAGREF=v0.40.26-dynres; TAGBASE=adcec0472
BASE=maxusai/ollama:sync-0.40.26-fold; BASE_STAMP=0.40.25-dynres-8-gadcec04; TAG=${TAG:-maxusai/ollama:v0.40.26-dynres}
MAY_CHANGE=(README.md)
die() { echo "### SWAP-V0426 FAILED $(date '+%F %T'): $*"; exit 1; }
echo "### SWAP-V0426 start $(date '+%F %T')"
docker image inspect "$BASE" >/dev/null 2>&1 || die "missing $BASE"
docker image inspect "$TAG" >/dev/null 2>&1 && die "$TAG already exists"
[ "$(git -C "$W" rev-parse HEAD)" = "$(git -C "$W" rev-parse "$TAGREF^{}")" ] || die "$W is not at $TAGREF"
[ -z "$(git -C "$W" status --porcelain)" ] || die "$W is not clean"
# a git diff that fails prints nothing, which would read as "nothing moved": each one must succeed
changed() { git -C "$W" diff --no-renames --name-only "$@"; }
moved=$(changed "$TAGBASE" HEAD -- . ':!docs' ':!*.go' "${MAY_CHANGE[@]/#/:(exclude,literal)}") || die "git diff $TAGBASE failed"
[ -z "$moved" ] || die "files this swap does not allow changed since $TAGBASE: $(echo $moved)"
gomoved=$(changed "$TAGBASE" HEAD -- '*.go' | tr '\n' ' ')
echo "### since $TAGBASE only docs/, Go source and allowed files changed; Go: ${gomoved:-none}"
echo "### allowed files that changed: $(changed "$TAGBASE" HEAD -- "${MAY_CHANGE[@]}" | tr '\n' ' ')"
bs=$(docker run --rm --entrypoint /bin/ollama "$BASE" --version 2>&1 | tail -1 | sed 's/.* //')
[ "$bs" = "$BASE_STAMP" ] || die "$BASE stamps $bs, not $BASE_STAMP"
cd "$W" || die "cd $W"
. scripts/env.sh >/dev/null
echo "### VERSION=$VERSION"
rm -rf "$OUT"; mkdir -p "$OUT"
CACHE=(); [ -d "$S/bkcache/build" ] && CACHE=(--cache-from "type=local,src=$S/bkcache/build")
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
echo "### SWAP-V0426 DONE $(date '+%F %T'): $TAG stamps $stamp, binary $want, image $(docker image inspect "$TAG" --format '{{.Id}}' | cut -c8-19)"
