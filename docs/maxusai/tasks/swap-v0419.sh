#!/bin/bash
# Tag v0.40.19-dynres (c59b25413, #517's merge) as a Go-only swap onto sync-0.40.19-fold, the image that passed gates
# 3-6 on CUDA, on the maintainer's word of 2026-12-03: "deploy v0.40.19-dynres to the CUDA host". f63beddcc (the
# image's build commit) to the tag changes nothing outside docs/ (checked below), so a full build of the tag would
# differ from this image in /usr/bin/ollama's version stamp alone. As swap-v0413.sh: refuse if anything outside docs/
# moved, build the publish-go target, copy the binary onto BASE, then check the stamp, the binary's sha and every
# payload file hash-identical to BASE.
# Host values (the buildx builder) come from a private env file kept on the host, not in this public fork;
# gate-host.env.example names them. W is a clean worktree at the tag.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_BUILDER; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory}; W=${W:-$S/wt-tag}; OUT=${OUT:-$S/gobin-v0419}
TAGREF=v0.40.19-dynres; TAGBASE=f63beddcc
BASE=maxusai/ollama:sync-0.40.19-fold; BASE_STAMP=0.40.16-dynres-7-gf63bedd; TAG=maxusai/ollama:v0.40.19-dynres
die() { echo "### SWAP-V0419 FAILED $(date '+%F %T'): $*"; exit 1; }
echo "### SWAP-V0419 start $(date '+%F %T')"
docker image inspect "$BASE" >/dev/null 2>&1 || die "missing $BASE"
docker image inspect "$TAG" >/dev/null 2>&1 && die "$TAG already exists"
[ "$(git -C "$W" rev-parse HEAD)" = "$(git -C "$W" rev-parse "$TAGREF^{}")" ] || die "$W is not at $TAGREF"
[ -z "$(git -C "$W" status --porcelain)" ] || die "$W is not clean"
moved=$(git -C "$W" diff --name-only "$TAGBASE" HEAD -- . ':!docs')
[ -z "$moved" ] || die "files outside docs/ changed since $TAGBASE: $(echo $moved)"
echo "### nothing outside docs/ changed since $TAGBASE"
bs=$(docker run --rm --entrypoint /bin/ollama "$BASE" --version 2>&1 | tail -1 | sed 's/.* //')
[ "$bs" = "$BASE_STAMP" ] || die "$BASE stamps $bs, not $BASE_STAMP"
cd "$W" || die "cd $W"
. scripts/env.sh >/dev/null
echo "### VERSION=$VERSION"
rm -rf "$OUT"; mkdir -p "$OUT"
docker buildx build --builder "$GATE_BUILDER" --platform=linux/amd64 ${OLLAMA_COMMON_BUILD_ARGS} --target publish-go \
  --output type=local,dest="$OUT" . > "$OUT.build.log" 2>&1 || die "publish-go failed (see $OUT.build.log)"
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
echo "### SWAP-V0419 DONE $(date '+%F %T'): $TAG stamps $stamp, binary $want, image $(docker image inspect "$TAG" --format '{{.Id}}' | cut -c8-19)"
