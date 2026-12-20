#!/bin/bash
# Gate 4 of the v0.40.25 fold: the CUDA image, a full build of the fold branch's HEAD (W) with the host's buildx
# builder, loaded as TAG. It refuses a dirty worktree and a build disk below MINFREE_GB, then checks what came out:
# the stamp equals scripts/env.sh's VERSION, llama-server reports b13494's commit, and the MLX library names the
# pinned MLX commit.
# Host values (the builder, the results directory on the build disk) come from a private env file kept on the host,
# not in this public fork; gate-host.env.example names them.
set -u
GATE_HOST_ENV=${GATE_HOST_ENV:-$HOME/.config/maxusai/gate-host.env}
. "$GATE_HOST_ENV" || { echo "### no gate host env at $GATE_HOST_ENV"; exit 2; }
for v in GATE_BUILDER GATE_RUNS; do [ -n "${!v:-}" ] || { echo "### $GATE_HOST_ENV sets no $v"; exit 2; }; done
S=${S:?S=the fold task directory, holding the worktree at \$S/wt}; W=${W:-$S/wt}
TAG=${TAG:-maxusai/ollama:sync-0.40.25-fold}; MINFREE_GB=${MINFREE_GB:-55}
WANT_LLAMA=${WANT_LLAMA:-22089e2be}; WANT_MLX=${WANT_MLX:-30cf178}
ts() { date '+%F %T'; }
die() { echo "### BUILD-0425 FAILED $(ts): $*"; exit 1; }
cd "$W" || die "cd $W"
[ -z "$(git status --porcelain --untracked-files=no)" ] || die "$W has uncommitted changes"
[ "$(cat LLAMA_CPP_VERSION)" = b13494 ] || die "LLAMA_CPP_VERSION is $(cat LLAMA_CPP_VERSION), not b13494"
free=$(df --output=avail -BG "$GATE_RUNS" | tail -1 | tr -dc 0-9)
[ "$free" -ge "$MINFREE_GB" ] || die "the build disk has ${free} GB free, below $MINFREE_GB"
. scripts/env.sh >/dev/null
echo "### BUILD-0425 start $(ts) head $(git rev-parse --short HEAD) VERSION=$VERSION builder=$GATE_BUILDER free=${free}G"
docker buildx build --builder "$GATE_BUILDER" --load --platform=linux/amd64 ${OLLAMA_COMMON_BUILD_ARGS} \
  -f Dockerfile -t "$TAG" . || die "docker buildx build failed"
stamp=$(docker run --rm --entrypoint /bin/ollama "$TAG" --version 2>&1 | tail -1 | sed 's/.* //')
[ "$stamp" = "$VERSION" ] || die "$TAG stamps '$stamp', not $VERSION"
llama=$(docker run --rm --entrypoint sh "$TAG" -c '/usr/lib/ollama/llama-server --version 2>&1' | grep -oE 'commit [0-9a-f]+' | head -1)
[ "${llama#commit }" = "$WANT_LLAMA" ] || die "llama-server reports '$llama', not $WANT_LLAMA"
# One line per MLX library, "path=version strings". The runtime image has no `strings` (no binutils): the first
# build of the v0.40.21 fold read nothing here and only warned. grep -a reads the binary in place, and an empty or wrong answer
# stops the gate, as the llama-server check does.
mlx=$(docker run --rm --entrypoint sh "$TAG" -c 'for l in $(find /usr/lib/ollama -name "libmlx.so*"); do
  echo "$l=$(grep -aoE "[0-9]+\.[0-9]+\.[0-9]+-[0-9]+-g[0-9a-f]{7}" "$l" | sort -u | tr "\n" " ")"; done')
[ -n "$mlx" ] || die "$TAG has no libmlx.so under /usr/lib/ollama"
bad=$(printf '%s\n' "$mlx" | grep -v "g$WANT_MLX")
[ -z "$bad" ] || die "libmlx does not name $WANT_MLX: $(echo $bad)"
echo "### BUILD-0425 DONE $(ts): $TAG stamps $stamp, llama-server $llama, libmlx $(echo $mlx), image $(docker image inspect "$TAG" --format '{{.Id}}' | cut -c8-19)"
