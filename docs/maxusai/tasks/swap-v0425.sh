#!/bin/bash
# Tag v0.40.25-dynres (#540's merge) as a Go-only swap onto sync-0.40.25-fold, the image that passed gates 3-6 on
# CUDA. Only on the maintainer's word. As swap-v0421.sh (refuse if any other file moved, build the publish-go target,
# copy the binary onto BASE, then check the stamp, the binary's sha and every payload file hash-identical to BASE),
# except for what may have moved since e7ba32554, the image's build commit. swap-v0421.sh allowed docs/ and Go source
# only, and would refuse this tag: #541 merged into the fold after the image was built and changed build files.
#   MAY_CHANGE   allowed by exact name, whatever they say: READMEs, and the Metal patch, which an Apple build alone reads.
#   REVIEWED_AS  CMake files the CUDA stages do read. Allowed only as they stand at REVIEWED, where they were read as
#                changing nothing off Apple and where the swapped image passed the pre-deploy check of 2026-12-22. They
#                are also what keeps the Metal patch off CUDA, so any later edit stops the swap until it is reviewed.
# The payload hash check cannot stand in for this: the payload is BASE's own, so it matches whatever the tag's build
# files say. This guard is what ties the tag's sources to the gated payload.
# Host values (the buildx builder) come from a private env file kept on the host, not in this public fork;
# gate-host.env.example names them. W is a clean worktree at the tag. TAG can be overridden for a rehearsal.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_BUILDER; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory}; W=${W:-$S/wt-tag}; OUT=${OUT:-$S/gobin-v0425}
TAGREF=v0.40.25-dynres; TAGBASE=e7ba32554; REVIEWED=8a9891a67
BASE=maxusai/ollama:sync-0.40.25-fold; BASE_STAMP=0.40.21-dynres-10-ge7ba325; TAG=${TAG:-maxusai/ollama:v0.40.25-dynres}
MAY_CHANGE=(README.md llama/compat/README.md mlx/compat/mlx-metal/README.md
  mlx/compat/mlx-metal/0001-metal-cpu-wait-checks-command-buffers.patch)
REVIEWED_AS=(cmake/local.cmake cmake/mlx-carry.cmake mlx/CMakeLists.txt)
die() { echo "### SWAP-V0425 FAILED $(date '+%F %T'): $*"; exit 1; }
echo "### SWAP-V0425 start $(date '+%F %T')"
docker image inspect "$BASE" >/dev/null 2>&1 || die "missing $BASE"
docker image inspect "$TAG" >/dev/null 2>&1 && die "$TAG already exists"
[ "$(git -C "$W" rev-parse HEAD)" = "$(git -C "$W" rev-parse "$TAGREF^{}")" ] || die "$W is not at $TAGREF"
[ -z "$(git -C "$W" status --porcelain)" ] || die "$W is not clean"
# a git diff that fails prints nothing, which would read as "nothing moved": each one must succeed
changed() { git -C "$W" diff --no-renames --name-only "$@"; }
moved=$(changed "$TAGBASE" HEAD -- . ':!docs' ':!*.go' "${MAY_CHANGE[@]/#/:(exclude,literal)}" \
  "${REVIEWED_AS[@]/#/:(exclude,literal)}") || die "git diff $TAGBASE failed"
[ -z "$moved" ] || die "files this swap does not allow changed since $TAGBASE: $(echo $moved)"
edited=$(changed "$REVIEWED" HEAD -- "${REVIEWED_AS[@]/#/:(literal)}") || die "git diff $REVIEWED failed"
[ -z "$edited" ] || die "build files changed since their review at $REVIEWED: $(echo $edited)"
gomoved=$(changed "$TAGBASE" HEAD -- '*.go' | tr '\n' ' ')
echo "### since $TAGBASE only docs/, Go source and allowed files changed; Go: ${gomoved:-none}"
echo "### allowed files that changed: $(changed "$TAGBASE" HEAD -- "${MAY_CHANGE[@]}" "${REVIEWED_AS[@]}" | tr '\n' ' ')"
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
echo "### SWAP-V0425 DONE $(date '+%F %T'): $TAG stamps $stamp, binary $want, image $(docker image inspect "$TAG" --format '{{.Id}}' | cut -c8-19)"
